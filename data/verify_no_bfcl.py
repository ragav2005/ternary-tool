from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from data.dedupe import dedupe_against_bfcl, load_bfcl_items
from data.schema import ToolExample


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail if any training example overlaps BFCL.")
    ap.add_argument("--train-jsonl", required=True, type=Path)
    ap.add_argument("--bfcl-cache", default="data/cache/bfcl", type=Path)
    ap.add_argument("--general-sim", type=float, default=0.90)
    ap.add_argument("--shared-fn-sim", type=float, default=0.75)
    args = ap.parse_args()

    examples: list[ToolExample] = []
    with args.train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples.append(
                ToolExample(
                    id=row["id"],
                    source=row["source"],
                    query=row["query"],
                    tools=row["tools"],
                    tool_calls=row.get("tool_calls", []),
                    refusal_text=row.get("refusal_text"),
                )
            )

    bfcl_items = load_bfcl_items(args.bfcl_cache)
    _, counts = dedupe_against_bfcl(
        examples,
        bfcl_items,
        general_sim_threshold=args.general_sim,
        shared_fn_sim_threshold=args.shared_fn_sim,
    )
    total_leaks = sum(counts.values())
    print(f"Checked {len(examples)} training rows against {len(bfcl_items)} BFCL items: {counts}")
    if total_leaks > 0:
        print(f"FAIL: Found {total_leaks} BFCL overlaps!", file=sys.stderr)
        sys.exit(1)
    print("PASS: Zero BFCL overlap detected.")


if __name__ == "__main__":
    main()
