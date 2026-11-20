from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from train.distill_data import (
    DistillCollator,
    DistillDataset,
    LengthBucketBatchSampler,
    verify_batch_cache_alignment,
)


def test_bucket_sampler_and_multiple_of_64_collation(tmp_path: Path):
    train_jsonl = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    split_path = tmp_path / "split.json"
    cache_dir.mkdir()

    rows = []
    offsets = [0]
    all_ids = []
    all_lps = []
    for i in range(6):
        p_len = 10 + i * 20
        t_len = 5 + i
        p_ids = [(7 * j) % 64 for j in range(p_len)]
        t_ids = [(11 * j + i) % 64 for j in range(t_len)]
        t_w = [2.0 if j == 1 else 1.0 for j in range(t_len)]
        rows.append(
            {
                "id": f"ex_{i}",
                "source": "xlam_irrelevance" if i == 2 else "xlam_60k",
                "prompt_text": "p",
                "target_text": "t",
                "prompt_ids": p_ids,
                "target_ids": t_ids,
                "target_weights": t_w,
            }
        )
        # Distinct cache row per token so an off-by-one inside a row is caught.
        rng = np.random.default_rng(i)
        row_ids = np.stack([rng.permutation(64)[:32] for _ in range(t_len)]).astype(np.int32)
        full = rng.normal(0, 2, size=(t_len, 64))
        full = full - np.log(np.exp(full).sum(-1, keepdims=True))
        row_lps = np.take_along_axis(full, row_ids, axis=1).astype(np.float16)
        all_ids.append(row_ids)
        all_lps.append(row_lps)
        offsets.append(offsets[-1] + t_len)

    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.save(cache_dir / "offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(cache_dir / "topk_ids.npy", np.concatenate(all_ids, axis=0))
    np.save(cache_dir / "topk_logprobs.npy", np.concatenate(all_lps, axis=0))
    split_path.write_text(
        json.dumps({"train_indices": [0, 1, 2, 3, 4], "dev_indices": [5], "dropped_indices": []}),
        encoding="utf-8",
    )

    ds = DistillDataset(train_jsonl, cache_dir, split_path, split="train", max_seq_len=1344)
    assert len(ds) == 5

    sampler = LengthBucketBatchSampler([ex["seq_len"] for ex in ds.examples], batch_size=2, seed=42)
    collator = DistillCollator(
        pad_token_id=151643,
        topk_ids=ds.topk_ids,
        topk_logprobs=ds.topk_logprobs,
        pad_to_multiple_of=64,
        max_seq_len=1344,
    )

    batches = [collator([ds[i] for i in idxs]) for idxs in sampler]
    assert len(batches) == 3
    for b in batches:
        assert b["input_ids"].shape[1] % 64 == 0
        assert b["input_ids"].shape[1] <= 1344
        verify_batch_cache_alignment(b, ds.offsets, ds.topk_ids, ds.topk_logprobs, vocab_size=64)

    # Verify set_epoch remixes batch composition when pool_batches is smaller than dataset
    sampler_mix = LengthBucketBatchSampler(
        [10 + i for i in range(20)], batch_size=2, seed=42, pool_batches=2
    )
    sampler_mix.set_epoch(0)
    ep0 = [tuple(sorted(b)) for b in sampler_mix]
    sampler_mix.set_epoch(1)
    ep1 = [tuple(sorted(b)) for b in sampler_mix]
    assert set(ep0) != set(ep1)


@pytest.mark.skipif(
    not Path("data/processed/week7_teacher_cache/topk_ids.npy").exists(),
    reason="Real week7 teacher cache not present on disk",
)
def test_real_week7_cache_split_and_alignment():
    train_ds = DistillDataset(split="train", max_seq_len=1344)
    dev_ds = DistillDataset(split="dev", max_seq_len=1344)
    assert len(train_ds) == 9362
    assert len(dev_ds) == 493

    collator = DistillCollator(
        pad_token_id=151643,
        topk_ids=train_ds.topk_ids,
        topk_logprobs=train_ds.topk_logprobs,
        pad_to_multiple_of=64,
        max_seq_len=1344,
    )

    # 1. Verify exact label + cache ID alignment across ALL 9,855 train + dev rows
    for ds in (train_ds, dev_ds):
        for i in range(0, len(ds), 16):
            chunk = [ds[j] for j in range(i, min(i + 16, len(ds)))]
            b = collator(chunk)
            assert b["input_ids"].shape[1] % 64 == 0
            assert b["input_ids"].shape[1] <= 1344
            for r, oi in enumerate(b["orig_indices"]):
                s, e = int(ds.offsets[oi]), int(ds.offsets[oi + 1])
                sup = (b["labels"][r] != -100).nonzero(as_tuple=False).squeeze(-1)
                assert len(sup) == e - s
                assert torch.equal(
                    b["topk_ids"][r, sup],
                    torch.from_numpy(np.asarray(ds.topk_ids[s:e], dtype=np.int64)),
                )
                assert torch.equal(
                    b["labels"][r, sup],
                    torch.tensor(chunk[r]["target_ids"], dtype=torch.long),
                )

    # 2. Full-vocab KL=0 + shift-detection test on a 3-row cross-source batch
    by_src = {}
    for ex in train_ds.examples:
        if ex["source"] not in by_src:
            by_src[ex["source"]] = ex
        if len(by_src) == 3:
            break

    batch = collator(list(by_src.values()))
    assert int(batch["is_irrelevance"].sum().item()) == 1
    verify_batch_cache_alignment(
        batch, train_ds.offsets, train_ds.topk_ids, train_ds.topk_logprobs, vocab_size=151936
    )
