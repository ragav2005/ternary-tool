from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def _iter_english(seed: int) -> Iterator[str]:
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    ).shuffle(seed=seed, buffer_size=64)
    for row in ds:
        text = str(row.get("text", "")).strip()
        if len(text) >= 128:
            yield text


def _iter_code(seed: int) -> Iterator[str]:
    langs = ["python", "javascript", "typescript", "go", "rust"]
    factories: list[tuple[str, Callable[[], Iterator]]] = []
    for i, lang in enumerate(langs):
        def _make(l=lang, s=seed + i) -> Iterator:
            ds = load_dataset(
                "bigcode/the-stack-smol-xl",
                data_dir=f"data/{l}",
                split="train",
                streaming=True,
            ).shuffle(seed=s, buffer_size=64)
            return iter(ds)
        factories.append((lang, _make))

    active: list[tuple[str, Iterator | None, Callable[[], Iterator]]] = [
        (lang, None, fn) for lang, fn in factories
    ]
    idx = 0
    while active:
        pos = idx % len(active)
        lang, it, fn = active[pos]
        if it is None:
            try:
                it = fn()
                active[pos] = (lang, it, fn)
            except Exception as e:
                print(f"[warn] Skipping code subset data/{lang}: {type(e).__name__}", flush=True)
                active.pop(pos)
                continue
        try:
            row = next(it)
            content = str(row.get("content", "")).strip()
            if len(content) >= 128:
                yield content
            idx += 1
        except StopIteration:
            active.pop(pos)


def _iter_json_structured(seed: int) -> Iterator[str]:
    for cfg in ("json_mode_singleturn", "json_mode_agentic"):
        try:
            ds = load_dataset(
                "NousResearch/hermes-function-calling-v1",
                cfg,
                split="train",
                streaming=True,
            )
            print(f"[info] Connected structured stream: hermes/{cfg}", flush=True)
            for row in ds:
                convs = row.get("conversations", [])
                joined = "\n".join(str(m.get("value", "")) for m in convs).strip()
                if len(joined) >= 128:
                    yield joined
        except Exception as e:
            print(f"[warn] Skipping structured stream hermes/{cfg}: {type(e).__name__}", flush=True)

    # Once Hermes JSON-mode rows finish, serialize structured JSON records from code metadata
    ds_fb = load_dataset(
        "bigcode/the-stack-smol-xl",
        data_dir="data/python",
        split="train",
        streaming=True,
    ).shuffle(seed=seed + 200, buffer_size=64)
    for row in ds_fb:
        content = str(row.get("content", "")).strip()
        if len(content) >= 128:
            payload = {
                "path": str(row.get("max_stars_repo_path", "module.py")),
                "repo": str(row.get("max_stars_repo_name", "unknown")),
                "language": "python",
                "line_count": content.count("\n") + 1,
                "content": content[:8192],
            }
            yield json.dumps(payload, ensure_ascii=False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_warmup(
    output_dir: Path,
    model_id: str = "Qwen/Qwen3-0.6B",
    total_tokens: int = 500_000_000,
    seq_len: int = 2048,
    tokens_per_shard: int = 25_000_000,
    ratios: tuple[float, float, float] = (0.60, 0.30, 0.10),
    seed: int = 42,
    check_sources_only: bool = False,
) -> None:
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    eos_id = tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(eos_id, int) and eos_id >= 0
    assert tok.vocab_size > 65535

    sources = {
        "english": _iter_english(seed),
        "code": _iter_code(seed + 1),
        "json_structured": _iter_json_structured(seed + 2),
    }

    if check_sources_only:
        for name, it in sources.items():
            sample = next(it)
            ids = tok(sample, add_special_tokens=False)["input_ids"]
            print(f"[check] {name}: OK | sample_chars={len(sample)} | sample_tokens={len(ids)}", flush=True)
        print(f"[check] <|endoftext|> id={eos_id} | dtype=uint32", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    seqs_total = total_tokens // seq_len
    seqs_per_shard = max(1, tokens_per_shard // seq_len)
    target_tokens_exact = seqs_total * seq_len

    names = ["english", "code", "json_structured"]
    budgets = {n: int(target_tokens_exact * r) for n, r in zip(names, ratios)}
    token_counts = {n: 0 for n in names}
    doc_counts = {n: 0 for n in names}

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    token_buf: list[int] = []
    shard_arr = np.empty((seqs_per_shard, seq_len), dtype=np.uint32)
    shard_fill = 0
    shard_idx = 0
    written_seqs = 0
    shards_meta: list[dict] = []
    t0 = time.time()

    def flush_shard() -> None:
        nonlocal shard_idx, shard_fill
        if shard_fill == 0:
            return
        view = shard_arr[:shard_fill]
        perm = list(range(shard_fill))
        rng.shuffle(perm)
        view[:] = view[perm]

        shard_path = output_dir / f"shard_{shard_idx:03d}.npy"
        np.save(shard_path, view)
        shards_meta.append({
            "file": shard_path.name,
            "num_seqs": int(view.shape[0]),
            "num_tokens": int(view.size),
            "sha256": _sha256(shard_path),
        })
        elapsed = max(1e-6, time.time() - t0)
        tok_s = (written_seqs * seq_len) / elapsed
        print(
            f"[shard {shard_idx:03d}] saved {shard_path.name} | "
            f"seqs={view.shape[0]} | total={written_seqs * seq_len:,}/{target_tokens_exact:,} "
            f"({tok_s:,.0f} tok/s) | mix={token_counts}",
            flush=True,
        )
        shard_fill = 0
        shard_idx += 1
        gc.collect()

    active = list(names)
    while written_seqs < seqs_total and active:
        total_so_far = max(1, sum(token_counts.values()))
        chosen = max(
            active,
            key=lambda n: (budgets[n] / target_tokens_exact) - (token_counts[n] / total_so_far),
        )
        try:
            text = next(sources[chosen])
        except StopIteration:
            print(f"[warn] Stream '{chosen}' exhausted at {token_counts[chosen]:,} tokens; reallocating.", flush=True)
            active.remove(chosen)
            continue

        ids = tok(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        ids.append(eos_id)
        token_buf.extend(ids)
        token_counts[chosen] += len(ids)
        doc_counts[chosen] += 1

        while len(token_buf) >= seq_len and written_seqs < seqs_total:
            shard_arr[shard_fill] = token_buf[:seq_len]
            del token_buf[:seq_len]
            shard_fill += 1
            written_seqs += 1

            if written_seqs % 1000 == 0:
                elapsed = max(1e-6, time.time() - t0)
                tok_s = (written_seqs * seq_len) / elapsed
                print(
                    f"[progress] seqs={written_seqs:,}/{seqs_total:,} | "
                    f"tokens={written_seqs * seq_len:,}/{target_tokens_exact:,} | "
                    f"{tok_s:,.0f} tok/s",
                    flush=True,
                )

            if shard_fill >= seqs_per_shard:
                flush_shard()

    if shard_fill > 0:
        flush_shard()

    manifest = {
        "model": model_id,
        "dtype": "uint32",
        "seq_len": seq_len,
        "eos_token": "<|endoftext|>",
        "eos_token_id": eos_id,
        "seed": seed,
        "target_ratios": dict(zip(names, ratios)),
        "source_token_counts": token_counts,
        "source_doc_counts": doc_counts,
        "total_seqs": written_seqs,
        "total_tokens": written_seqs * seq_len,
        "shards": shards_meta,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {written_seqs * seq_len:,} tokens across {len(shards_meta)} uint32 shards in {output_dir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build packed 2048-token uint32 warm-up corpus shards.")
    ap.add_argument("--output-dir", default="data/processed/warmup_0.5b", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--total-tokens", type=int, default=500_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--tokens-per-shard", type=int, default=25_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-sources", action="store_true")
    args = ap.parse_args()

    build_warmup(
        output_dir=args.output_dir,
        model_id=args.model,
        total_tokens=args.total_tokens,
        seq_len=args.seq_len,
        tokens_per_shard=args.tokens_per_shard,
        seed=args.seed,
        check_sources_only=args.check_sources,
    )


if __name__ == "__main__":
    main()
