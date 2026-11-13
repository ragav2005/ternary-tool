from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from data.converters import convert_hermes, convert_xlam_60k, convert_xlam_irrelevance
from data.dedupe import dedupe_against_bfcl, dedupe_within_train, load_bfcl_items
from data.formatting import render_prompt_and_target
from data.schema import ToolExample
from data.span_marker import compute_target_token_weights


def _sample_converted(
    ds,
    converter,
    target_n: int,
    rng: random.Random,
    oversample_factor: float = 1.25,
) -> tuple[list[ToolExample], int]:
    """Shuffle indices with fixed seed and convert up to target_n * oversample_factor valid rows."""
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    cap = min(len(indices), int(target_n * oversample_factor))
    items: list[ToolExample] = []
    skipped = 0
    for idx in indices:
        if len(items) >= cap:
            break
        try:
            items.append(converter(ds[idx], idx))
        except Exception:
            skipped += 1
    return items, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Week 6 Phase 3 tool-calling training set.")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--n-xlam60k", type=int, default=6000)
    ap.add_argument("--n-xlam-irrel", type=int, default=2000)
    ap.add_argument("--n-hermes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--hard-max-len", type=int, default=2048)
    ap.add_argument("--bfcl-cache", default="data/cache/bfcl")
    ap.add_argument("--output-dir", default="data/processed/week6_v1", type=Path)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    print("Loading HF datasets...")
    ds_xlam60k = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    ds_irrel = load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train")
    ds_hermes_st = load_dataset("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train")
    ds_hermes_gl = load_dataset("NousResearch/hermes-function-calling-v1", "glaive_func_calling", split="train")
    ds_hermes = list(ds_hermes_st) + list(ds_hermes_gl)

    xlam60k_ex, skip_60k = _sample_converted(ds_xlam60k, convert_xlam_60k, args.n_xlam60k, rng)
    irrel_ex, skip_irrel = _sample_converted(ds_irrel, convert_xlam_irrelevance, args.n_xlam_irrel, rng)
    hermes_ex, skip_hermes = _sample_converted(ds_hermes, convert_hermes, args.n_hermes, rng)

    combined = xlam60k_ex + irrel_ex + hermes_ex
    print(f"Converted candidates: xlam_60k={len(xlam60k_ex)} (skip {skip_60k}), "
          f"xlam_irrel={len(irrel_ex)} (skip {skip_irrel}), hermes={len(hermes_ex)} (skip {skip_hermes})")

    # 1. BFCL dedupe
    bfcl_items = load_bfcl_items(args.bfcl_cache)
    after_bfcl, bfcl_counts = dedupe_against_bfcl(combined, bfcl_items)
    print(f"BFCL dedupe removed: {bfcl_counts} | remaining={len(after_bfcl)}")

    # 2. Render + tokenize + compute span weights
    rendered: list[dict[str, Any]] = []
    render_errors = 0
    for ex in after_bfcl:
        try:
            prompt_text, target_text = render_prompt_and_target(ex, tokenizer)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            target_ids, target_weights = compute_target_token_weights(target_text, tokenizer)
        except Exception:
            render_errors += 1
            continue
        rendered.append({
            **ex.to_dict(),
            "prompt_text": prompt_text,
            "target_text": target_text,
            "prompt_ids": prompt_ids,
            "target_ids": target_ids,
            "target_weights": target_weights,
            "total_len": len(prompt_ids) + len(target_ids),
        })

    # 3. Intra-train exact prompt dedupe
    deduped, intra_removed = dedupe_within_train(rendered)
    print(f"Intra-train prompt dedupe removed: {intra_removed} | render_errors={render_errors}")

    # 4. Token-length distribution & p99 cut (drop longer rows, never truncate)
    lengths = np.array([r["total_len"] for r in deduped], dtype=np.int32)
    p50, p90, p95, p99, max_l = [int(np.percentile(lengths, q)) for q in (50, 90, 95, args.percentile, 100)]
    cutoff = min(p99, args.hard_max_len)
    filtered = [r for r in deduped if r["total_len"] <= cutoff]
    dropped_len = len(deduped) - len(filtered)
    print(f"Lengths p50={p50} p90={p90} p95={p95} p99={p99} max={max_l} -> cutoff={cutoff}, dropped={dropped_len}")

    # 5. Trim each source back to exact target quotas (6k / 2k / 2k)
    quotas = {
        "xlam_60k": args.n_xlam60k,
        "xlam_irrelevance": args.n_xlam_irrel,
        "hermes": args.n_hermes,
    }
    by_source: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    for r in filtered:
        src = r["source"]
        if len(by_source[src]) < quotas[src]:
            by_source[src].append(r)

    final_rows = by_source["xlam_60k"] + by_source["xlam_irrelevance"] + by_source["hermes"]
    rng.shuffle(final_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "seed": args.seed,
        "model": args.model,
        "bfcl_items_checked": len(bfcl_items),
        "conversion_skipped": {"xlam_60k": skip_60k, "xlam_irrelevance": skip_irrel, "hermes": skip_hermes},
        "render_errors": render_errors,
        "bfcl_removed": bfcl_counts,
        "intra_train_prompt_removed": intra_removed,
        "length_percentiles": {"p50": p50, "p90": p90, "p95": p95, "p99": p99, "max": max_l},
        "max_seq_len_cutoff": cutoff,
        "dropped_over_max_len": dropped_len,
        "final_counts": {k: len(v) for k, v in by_source.items()},
        "final_total": len(final_rows),
        "total_assistant_tokens": sum(len(r["target_ids"]) for r in final_rows),
        "total_tokens": sum(r["total_len"] for r in final_rows),
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_jsonl)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
