from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.formatting import render_prompt_and_target
from data.schema import ToolExample, normalize_tool
from eval.gbnf_builder import build_qwen_tool_gbnf
from train.dev_eval import score_prediction


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def call_completion(base_url: str, model: str, prompt: str, grammar: str | None, max_tokens: int = 512) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stop": ["<|im_end|>"],
    }
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["text"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--server-model", default="model")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tools-json", type=Path, default=REPO_ROOT / "eval/whiteboard_tools.json")
    ap.add_argument("--test-jsonl", type=Path, default=REPO_ROOT / "eval/whiteboard_test.jsonl")
    ap.add_argument("--grammar", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/results.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    raw_tools = json.loads(args.tools_json.read_text(encoding="utf-8"))
    tool_map = {normalize_tool(t)["function"]["name"]: normalize_tool(t) for t in raw_tools}
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    rows = [json.loads(l) for l in args.test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    exact_cnt = 0
    malformed_cnt = 0
    for r in rows:
        tnames = r.get("tool_names", ["*"])
        tools = list(tool_map.values()) if tnames == ["*"] else [tool_map[k] for k in tnames]
        ex = ToolExample(
            id=r["id"],
            source="whiteboard_eval",
            query=r["query"],
            tools=tools,
            tool_calls=r.get("gold_calls", []),
            refusal_text="No available tool fits this request." if r.get("category") == "no-tool" else None,
        )
        prompt_text, _ = render_prompt_and_target(ex, tok)
        gbnf = build_qwen_tool_gbnf(tools) if args.grammar else None
        pred = call_completion(args.base_url, args.server_model, prompt_text, gbnf)
        sc = score_prediction(pred, r.get("gold_calls", []), is_irrelevance=(r.get("category") == "no-tool"))
        exact_cnt += int(sc["exact"])
        malformed_cnt += int(sc["malformed"])

    n = len(rows)
    ast_acc = round(100.0 * exact_cnt / n, 2) if n else 0.0
    mal_rate = round(malformed_cnt / n, 4) if n else 0.0
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha(),
        "variant": args.variant,
        "bfcl_model": args.server_model,
        "grammar": args.grammar,
        "split": "whiteboard_160",
        "ast_accuracy": ast_acc,
        "malformed_json_rate": mal_rate,
        "n_items": n,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry))


if __name__ == "__main__":
    main()
