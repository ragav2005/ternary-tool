import argparse
import concurrent.futures
import json
import math
import urllib.request
from pathlib import Path
from transformers import AutoTokenizer
from train.distill_data import DistillDataset
from train.dev_eval import score_prediction, extract_parsed_tool_calls


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def complete(base_url: str, model: str, prompt: str, max_tokens: int = 512) -> tuple[str, str]:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    return choice["text"], choice.get("finish_reason", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-FC")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    split = json.loads(Path("data/splits/week6_v1_split.json").read_text(encoding="utf-8"))
    raw_lines = Path("data/processed/week6_v1/train.jsonl").read_text(encoding="utf-8").splitlines()
    train_tools = set()
    for idx in split["train_indices"]:
        row = json.loads(raw_lines[idx])
        for tc in row.get("tool_calls", []):
            if tc.get("name"):
                train_tools.add(tc["name"])

    dev_ds = DistillDataset(
        train_jsonl="data/processed/week6_v1/train.jsonl",
        cache_dir="data/processed/week7_teacher_cache",
        split_path="data/splits/week6_v1_split.json",
        split="dev",
        max_seq_len=1344,
    )
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", use_fast=True)

    items = []
    for i in range(len(dev_ds)):
        it = dev_ds[i]
        gold = it["tool_calls"]
        if it["is_irrelevance"] or not gold:
            bucket = "irrelevance"
        elif all(tc.get("name") in train_tools for tc in gold):
            bucket = "seen_tool"
        else:
            bucket = "unseen_tool"
        items.append((i, it, bucket, tok.decode(it["prompt_ids"], skip_special_tokens=False)))

    def eval_one(entry):
        i, it, bucket, prompt = entry
        pred, finish_reason = complete(args.base_url, args.model, prompt)
        sc = score_prediction(pred, it["tool_calls"], it["is_irrelevance"])
        parsed, malformed = extract_parsed_tool_calls(pred)
        gold_names = sorted(tc.get("name", "") for tc in it["tool_calls"])
        pred_names = sorted(tc.get("name", "") for tc in (parsed or []))
        name_match = (not it["is_irrelevance"]) and (parsed is not None) and (pred_names == gold_names)
        false_refusal = (not it["is_irrelevance"]) and (parsed is None) and (not malformed)
        return {
            "idx": i,
            "id": it.get("id", str(i)),
            "source": it.get("source", "dev"),
            "bucket": bucket,
            "exact": bool(sc["exact"]),
            "name_match": bool(name_match),
            "malformed": bool(malformed),
            "false_refusal": bool(false_refusal),
            "truncated": finish_reason == "length",
            "gold_names": gold_names,
            "pred_names": pred_names,
        }

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for done, res in enumerate(ex.map(eval_one, items), 1):
            results.append(res)
            if done % 100 == 0 or done == len(items):
                print(f"[{args.variant}] {done}/{len(items)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")

    print(f"\n=== {args.variant} (week6_v1 dev, N={len(results)}) ===")
    for b in ["seen_tool", "unseen_tool", "irrelevance"]:
        sub = [r for r in results if r["bucket"] == b]
        n = len(sub)
        k = sum(r["exact"] for r in sub)
        nm = sum(r["name_match"] for r in sub)
        mal = sum(r["malformed"] for r in sub)
        fr = sum(r["false_refusal"] for r in sub)
        tr = sum(r["truncated"] for r in sub)
        lo, hi = wilson_ci(k, n)
        extra = f" | name_acc={100*nm/n:5.1f}% | false_refusal={100*fr/n:4.1f}%" if b != "irrelevance" else ""
        print(f"  {b:12s} (n={n:3d}): AST={100*k/n:5.1f}% [{lo:4.1f}, {hi:4.1f}]{extra} | mal={mal} | trunc={tr}")


if __name__ == "__main__":
    main()
