from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def assert_tokenizers_match(student_id: str, teacher_id: str) -> None:
    s_tok = AutoTokenizer.from_pretrained(student_id, use_fast=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_id, use_fast=True)

    assert s_tok.vocab_size == t_tok.vocab_size, (
        f"Vocab size mismatch: {s_tok.vocab_size} vs {t_tok.vocab_size}"
    )
    assert s_tok.get_vocab() == t_tok.get_vocab(), "Token-to-ID vocab mapping differs"
    assert s_tok.all_special_tokens == t_tok.all_special_tokens, "Special tokens differ"
    assert s_tok.all_special_ids == t_tok.all_special_ids, "Special token IDs differ"

    s_json = json.loads(s_tok.backend_tokenizer.to_str())
    t_json = json.loads(t_tok.backend_tokenizer.to_str())
    s_merges = hashlib.sha256(json.dumps(s_json["model"].get("merges", [])).encode()).hexdigest()
    t_merges = hashlib.sha256(json.dumps(t_json["model"].get("merges", [])).encode()).hexdigest()
    assert s_merges == t_merges, "BPE merges differ between student and teacher tokenizers"


@torch.no_grad()
def cache_teacher_topk(
    train_jsonl: Path,
    output_dir: Path,
    teacher_model_id: str = "Qwen/Qwen3-4B",
    student_model_id: str = "Qwen/Qwen3-0.6B",
    top_k: int = 32,
    batch_size: int = 4,
    dtype_str: str = "bf16",
    max_examples: int | None = None,
    spot_check_n: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    assert_tokenizers_match(student_model_id, teacher_model_id)
    tokenizer = AutoTokenizer.from_pretrained(student_model_id, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    rows: list[dict[str, Any]] = []
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if max_examples is not None and len(rows) >= max_examples:
                break

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
    dtype = dtype_map[dtype_str]
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GPU does not support native BF16 (e.g., Tesla T4). "
            "Use --dtype fp32 for a small dry run or run the real cache on a BF16 GPU (4090/L4/A100)."
        )

    print(f"Loading teacher {teacher_model_id} in {dtype_str} on {device}...")
    model = AutoModelForCausalLM.from_pretrained(teacher_model_id, dtype=dtype).to(device)
    model.eval()

    n_rows = len(rows)
    target_lens = [len(r["target_ids"]) for r in rows]
    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(target_lens, out=offsets[1:])
    total_target_tokens = int(offsets[-1])

    all_topk_ids = np.empty((total_target_tokens, top_k), dtype=np.int32)
    all_topk_logprobs = np.empty((total_target_tokens, top_k), dtype=np.float16)
    all_logsumexp = np.empty((total_target_tokens,), dtype=np.float32)

    order = sorted(range(n_rows), key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["target_ids"]))

    stats_overall = [0, 0]
    stats_span = [0, 0]
    stats_non_span = [0, 0]
    by_source: dict[str, dict[str, list[int]]] = {}

    done = 0
    for b_start in range(0, n_rows, batch_size):
        batch_idxs = order[b_start : b_start + batch_size]
        seqs = [rows[i]["prompt_ids"] + rows[i]["target_ids"] for i in batch_idxs]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((len(batch_idxs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch_idxs), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits

        for bi, row_idx in enumerate(batch_idxs):
            row = rows[row_idx]
            p_len = len(row["prompt_ids"])
            t_len = len(row["target_ids"])

            # Position (p_len - 1) predicts target_ids[0], ..., (p_len + t_len - 2) predicts target_ids[-1]
            t_logits = logits[bi, p_len - 1 : p_len + t_len - 1, :].float()
            lse = torch.logsumexp(t_logits, dim=-1)
            log_probs = t_logits - lse.unsqueeze(-1)
            top_vals, top_ids = torch.topk(log_probs, k=top_k, dim=-1)

            s_off, e_off = int(offsets[row_idx]), int(offsets[row_idx + 1])
            top_ids_np = top_ids.cpu().numpy().astype(np.int32)
            all_topk_ids[s_off:e_off] = top_ids_np
            all_topk_logprobs[s_off:e_off] = top_vals.cpu().numpy().astype(np.float16)
            all_logsumexp[s_off:e_off] = lse.cpu().numpy().astype(np.float32)

            gold = np.asarray(row["target_ids"], dtype=np.int32)
            pred = top_ids_np[:, 0]
            matches = pred == gold
            weights = np.asarray(row["target_weights"], dtype=np.float32)
            span_mask = weights > 1.5

            src = row["source"]
            if src not in by_source:
                by_source[src] = {"overall": [0, 0], "span": [0, 0]}

            m_all, n_all = int(matches.sum()), t_len
            m_sp, n_sp = int(matches[span_mask].sum()), int(span_mask.sum())
            m_ns, n_ns = m_all - m_sp, n_all - n_sp

            stats_overall[0] += m_all
            stats_overall[1] += n_all
            stats_span[0] += m_sp
            stats_span[1] += n_sp
            stats_non_span[0] += m_ns
            stats_non_span[1] += n_ns
            by_source[src]["overall"][0] += m_all
            by_source[src]["overall"][1] += n_all
            by_source[src]["span"][0] += m_sp
            by_source[src]["span"][1] += n_sp

        del logits, input_ids, attn_mask
        done += len(batch_idxs)
        if done % 100 == 0 or done == n_rows:
            if device == "cuda":
                torch.cuda.empty_cache()
            acc = stats_overall[0] / max(1, stats_overall[1])
            sp_acc = stats_span[0] / max(1, stats_span[1])
            print(f"[{done}/{n_rows}] top1_overall={acc:.3f} | top1_span={sp_acc:.3f}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "topk_ids.npy", all_topk_ids)
    np.save(output_dir / "topk_logprobs.npy", all_topk_logprobs)
    np.save(output_dir / "logsumexp.npy", all_logsumexp)
    np.save(output_dir / "offsets.npy", offsets)

    def _rate(pair: list[int]) -> float | None:
        return round(pair[0] / pair[1], 4) if pair[1] > 0 else None

    summary = {
        "teacher_model": teacher_model_id,
        "student_model": student_model_id,
        "dtype": dtype_str,
        "top_k": top_k,
        "num_examples": n_rows,
        "total_target_tokens": total_target_tokens,
        "agreement": {
            "overall": _rate(stats_overall),
            "span_weight_2": _rate(stats_span),
            "non_span_weight_1": _rate(stats_non_span),
            "by_source": {
                src: {"overall": _rate(v["overall"]), "span_weight_2": _rate(v["span"])}
                for src, v in sorted(by_source.items())
            },
        },
        "row_ids": [r["id"] for r in rows],
    }
    (output_dir / "meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    rng = random.Random(seed)
    sample_idxs = rng.sample(range(n_rows), min(spot_check_n, n_rows))
    print("\n=== Spot Check (Gold vs Teacher Top-1) ===")
    for idx in sample_idxs:
        r = rows[idx]
        s_off, e_off = int(offsets[idx]), int(offsets[idx + 1])
        pred_ids = all_topk_ids[s_off:e_off, 0].tolist()
        gold_ids = r["target_ids"]
        acc = sum(p == g for p, g in zip(pred_ids, gold_ids)) / max(1, len(gold_ids))
        print(f"[{r['id']} | {r['source']} | tok_acc={acc:.1%}]")
        print(f"  GOLD : {tokenizer.decode(gold_ids)!r}")
        print(f"  TEACH: {tokenizer.decode(pred_ids)!r}")

    print("\n=== Agreement Summary ===")
    print(json.dumps(summary["agreement"], indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Cache top-32 full-vocab teacher log-probs.")
    ap.add_argument("--train-jsonl", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--teacher", default="Qwen/Qwen3-4B")
    ap.add_argument("--student", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", choices=["bf16", "fp32", "fp16"], default="bf16")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--spot-check", type=int, default=10)
    args = ap.parse_args()

    cache_teacher_topk(
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        teacher_model_id=args.teacher,
        student_model_id=args.student,
        top_k=args.top_k,
        batch_size=args.batch_size,
        dtype_str=args.dtype,
        max_examples=args.max_examples,
        spot_check_n=args.spot_check,
    )


if __name__ == "__main__":
    main()
