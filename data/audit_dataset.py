# data/audit_dataset.py
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from transformers import AutoTokenizer

from data.dedupe import normalize_query


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail if any integrity invariant fails on train.jsonl.")
    ap.add_argument("--train-jsonl", required=True, type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    issues = Counter()
    by_source = defaultdict(Counter)
    norm_query_tools: dict[tuple[str, tuple[str, ...]], list[str]] = defaultdict(list)

    with args.train_jsonl.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    for r in rows:
        src = r["source"]
        p_text, t_text = r["prompt_text"], r["target_text"]
        p_ids, t_ids, w = r["prompt_ids"], r["target_ids"], r["target_weights"]
        tools, calls = r["tools"], r["tool_calls"]

        if tok(p_text + t_text, add_special_tokens=False)["input_ids"] != p_ids + t_ids:
            issues["bpe_boundary_mismatch"] += 1
        if not p_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
            issues["bad_prompt_suffix"] += 1
        if not t_ids or t_ids[-1] != im_end_id or t_ids.count(im_end_id) != 1:
            issues["bad_im_end"] += 1
        if len(t_ids) != len(w):
            issues["weight_len_mismatch"] += 1

        declared = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools if t.get("function", {}).get("name")}
        if not declared:
            issues["empty_tools"] += 1

        if calls:
            by_source[src]["tool_call"] += 1
            if len(calls) > 1:
                by_source[src]["parallel_call"] += 1
            if not any(x == 2.0 for x in w):
                issues["tool_call_zero_span_weights"] += 1
            for c in calls:
                cname = c["name"]
                if cname not in declared:
                    issues["call_name_not_in_tools"] += 1
                else:
                    props = declared[cname].get("properties", {})
                    req = declared[cname].get("required", [])
                    args_dict = c.get("arguments", {})
                    if set(args_dict.keys()) - set(props.keys()):
                        issues["arg_key_not_in_schema"] += 1
                    if set(req) - set(args_dict.keys()):
                        issues["missing_required_arg"] += 1
        else:
            by_source[src]["no_tool"] += 1
            if any(x != 1.0 for x in w):
                issues["no_tool_nonzero_span_weight"] += 1
            if "<tool_call>" in t_text or "functioncall" in t_text.lower():
                issues["no_tool_leaked_call_tag"] += 1

        qkey = (normalize_query(r["query"]), tuple(sorted(declared.keys())))
        norm_query_tools[qkey].append(t_text)

    dups = sum(len(v) - 1 for v in norm_query_tools.values() if len(v) > 1)
    if dups:
        issues["normalized_query_tool_dups"] = dups

    print(f"Audited {len(rows)} rows | by_source={ {k: dict(v) for k, v in by_source.items()} }")
    if issues:
        print(f"FAIL: {dict(issues)}", file=sys.stderr)
        sys.exit(1)
    print("PASS: Zero integrity, schema, BPE, span-weight, or collision issues.")


if __name__ == "__main__":
    main()
