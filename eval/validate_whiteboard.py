# eval/validate_whiteboard.py
from __future__ import annotations
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from data.dedupe import normalize_query
from data.formatting import render_prompt_and_target
from data.schema import ToolExample, normalize_tool, validate_tool_call_schema

VALID_CATEGORIES = {"simple", "multiple", "parallel", "no-tool"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate hand-written whiteboard test set and export review.")
    ap.add_argument("--tools-json", default="eval/whiteboard_tools.json", type=Path)
    ap.add_argument("--test-jsonl", default="eval/whiteboard_test.jsonl", type=Path)
    ap.add_argument("--train-jsonl", default="data/processed/week6_v1/train.jsonl", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--export-review", type=Path, default=None)
    ap.add_argument("--review-seed", type=int, default=42)
    args = ap.parse_args()

    raw_tools = json.loads(args.tools_json.read_text(encoding="utf-8"))
    tool_map = {
        normalize_tool(t)["function"]["name"]: normalize_tool(t)
        for t in raw_tools
    }

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    train_queries: set[str] = set()
    if args.train_jsonl.exists():
        with args.train_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                train_queries.add(normalize_query(json.loads(line)["query"]))

    rows = []
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    cats = Counter()
    errors: list[str] = []

    with args.test_jsonl.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rid = r.get("id", f"line_{lineno}")
            cat = r.get("category")
            query = str(r.get("query", "")).strip()
            gold = r.get("gold_calls", [])

            if rid in seen_ids:
                errors.append(f"{rid}: duplicate id")
            seen_ids.add(rid)

            if cat not in VALID_CATEGORIES:
                errors.append(f"{rid}: invalid category {cat!r}")
                continue
            if not query:
                errors.append(f"{rid}: empty query")
                continue

            norm_q = normalize_query(query)
            if norm_q in seen_queries:
                errors.append(f"{rid}: duplicate query inside test set")
            seen_queries.add(norm_q)

            tnames = r.get("tool_names", ["*"])
            if tnames == ["*"]:
                tools = list(tool_map.values())
            else:
                missing = [n for n in tnames if n not in tool_map]
                if missing:
                    errors.append(f"{rid}: unknown tool_names {missing}")
                    continue
                tools = [tool_map[n] for n in tnames]

            if cat == "simple" and (len(tools) != 1 or len(gold) != 1):
                errors.append(f"{rid}: 'simple' requires 1 tool and 1 gold call (got {len(tools)} tools, {len(gold)} calls)")
            elif cat == "multiple" and (len(tools) < 2 or len(gold) != 1):
                errors.append(f"{rid}: 'multiple' requires >=2 tools and 1 gold call (got {len(tools)} tools, {len(gold)} calls)")
            elif cat == "parallel" and len(gold) < 2:
                errors.append(f"{rid}: 'parallel' requires >=2 gold calls (got {len(gold)})")
            elif cat == "no-tool" and len(gold) != 0:
                errors.append(f"{rid}: 'no-tool' requires 0 gold calls (got {len(gold)})")

            if norm_q in train_queries:
                errors.append(f"{rid}: query overlaps training set")

            ex = ToolExample(
                id=rid,
                source="whiteboard_eval",
                query=query,
                tools=tools,
                tool_calls=gold,
                refusal_text="No available tool fits this request." if cat == "no-tool" else None,
            )
            try:
                validate_tool_call_schema(ex)
                render_prompt_and_target(ex, tok)
            except Exception as e:
                errors.append(f"{rid}: {e}")
                continue

            cats[cat] += 1
            rows.append((r, tools))

    print(f"Validated {len(rows)} cases | categories={dict(cats)}")
    if len(rows) < 150:
        print(f"[note] Target is 150-200 cases (currently {len(rows)}).")
    if cats["no-tool"] < 30:
        print(f"[note] Target is 30-40 'no-tool' cases (currently {cats['no-tool']}).")

    if errors:
        print(f"FAIL ({len(errors)} errors):", file=sys.stderr)
        for e in errors[:20]:
            print("  -", e, file=sys.stderr)
        sys.exit(1)

    print("PASS: All whiteboard test cases valid and leak-free.")

    if args.export_review and rows:
        rng = random.Random(args.review_seed)
        by_cat: dict[str, list] = {c: [] for c in VALID_CATEGORIES}
        for item in rows:
            by_cat[item[0]["category"]].append(item)

        picked = []
        for c in ("simple", "multiple", "parallel", "no-tool"):
            pool = by_cat[c]
            picked.extend(rng.sample(pool, min(5, len(pool))))
        rng.shuffle(picked)

        lines = [
            "# Whiteboard Test Set — 20-Case Review Sheet",
            "",
            "Check each item: does the gold tool call(s) match the user query given the available tools? Mark `[x]` if unambiguous and accurate, or write a note if anything looks off.",
            "",
        ]
        for i, (r, tools) in enumerate(picked, 1):
            tlist = ", ".join(t["function"]["name"] for t in tools)
            lines.extend([
                f"## {i}. `{r['id']}` ({r['category']})",
                f"- **Available tools:** `{tlist}`",
                f"- **User query:** {r['query']}",
                f"- **Gold answer:**\n```json\n{json.dumps(r['gold_calls'], ensure_ascii=False)}\n```",
                "- **Check:** [ ] Unambiguous & correct  |  **Notes:**",
                "",
            ])
        args.export_review.write_text("\n".join(lines), encoding="utf-8")
        print(f"Exported {len(picked)} cases for review -> {args.export_review}")


if __name__ == "__main__":
    main()
