import argparse
import csv
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ["simple_python", "multiple", "parallel", "irrelevance"]

def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

def malformed_rate(result_file: Path) -> float:
    if not result_file.exists():
        return -1.0
    rows = [json.loads(line) for line in result_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return -1.0
    bad = 0
    for row in rows:
        raw = str(row.get("result", ""))
        calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, flags=re.DOTALL)
        if calls:
            for c in calls:
                try:
                    json.loads(c)
                except Exception:
                    bad += 1
                    break
        elif "<tool_call>" in raw:
            bad += 1
    return round(bad / len(rows), 4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, help="e.g. A_4B_F16 or B_0.6B_F16")
    parser.add_argument("--bfcl-model", required=True, help="e.g. Qwen/Qwen3-0.6B-FC")
    parser.add_argument("--grammar", action="store_true")
    parser.add_argument("--bfcl-root", default="eval/bfcl_runs")
    parser.add_argument("--out", default="results/results.jsonl")
    args = parser.parse_args()

    model_dir = args.bfcl_model.replace("/", "_")
    root = Path(args.bfcl_root)
    csv_path = root / "score" / "data_non_live.csv"

    scores = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            for row in rows:
                if row.get("Model", "").strip() in (args.bfcl_model, model_dir):
                    scores = row
                    break
            if not scores and len(rows) == 1:
                scores = rows[0]

    col_map = {
        "simple_python": "Python Simple AST",
        "multiple": "Multiple AST",
        "parallel": "Parallel AST",
        "irrelevance": "Irrelevance Detection",
    }

    sha = git_sha()
    ts = datetime.now(timezone.utc).isoformat()
    out_path = Path(args.out)

    with out_path.open("a", encoding="utf-8") as out_f:
        for split in SPLITS:
            res_file = root / "result" / model_dir / "non_live" / f"BFCL_v4_{split}_result.json"
            if not res_file.exists():
                res_file = root / "result" / model_dir / f"BFCL_v4_{split}_result.json"
            entry = {
                "timestamp": ts,
                "git_commit": sha,
                "variant": args.variant,
                "bfcl_model": args.bfcl_model,
                "grammar": args.grammar,
                "split": split,
                "ast_accuracy": scores.get(col_map[split], "N/A"),
                "malformed_json_rate": malformed_rate(res_file),
            }
            out_f.write(json.dumps(entry) + "\n")
            print(entry)

if __name__ == "__main__":
    main()
