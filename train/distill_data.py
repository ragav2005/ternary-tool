from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from train.loss import compute_distill_loss


class DistillDataset(Dataset):
    """Loads frozen train/dev split rows paired with sliced teacher top-32 cache spans."""

    def __init__(
        self,
        train_jsonl: str | Path = "data/processed/week6_v1/train.jsonl",
        cache_dir: str | Path = "data/processed/week7_teacher_cache",
        split_path: str | Path = "data/splits/week6_v1_split.json",
        split: str = "train",
        max_seq_len: int = 1344,
    ) -> None:
        if split not in ("train", "dev"):
            raise ValueError(f"split must be 'train' or 'dev', got {split!r}")

        self.train_jsonl = Path(train_jsonl)
        self.cache_dir = Path(cache_dir)
        self.split_path = Path(split_path)
        self.split = split
        self.max_seq_len = max_seq_len

        raw_rows = [
            json.loads(line)
            for line in self.train_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        offsets = np.load(self.cache_dir / "offsets.npy")
        if len(raw_rows) != len(offsets) - 1:
            raise ValueError(
                f"Row count ({len(raw_rows)}) != offsets length - 1 ({len(offsets) - 1})"
            )

        self.topk_ids = np.load(self.cache_dir / "topk_ids.npy", mmap_mode="r")
        self.topk_logprobs = np.load(self.cache_dir / "topk_logprobs.npy", mmap_mode="r")
        self.offsets = offsets

        split_data = json.loads(self.split_path.read_text(encoding="utf-8"))
        selected_indices: list[int] = split_data[f"{split}_indices"]
        dropped_set = set(split_data.get("dropped_indices", []))
        if set(selected_indices) & dropped_set:
            raise ValueError(f"{split}_indices overlaps with dropped_indices")

        self.examples: list[dict[str, Any]] = []
        for orig_idx in selected_indices:
            r = raw_rows[orig_idx]
            s, e = int(offsets[orig_idx]), int(offsets[orig_idx + 1])
            p_ids = r["prompt_ids"]
            t_ids = r["target_ids"]
            t_w = r["target_weights"]
            seq_len = len(p_ids) + len(t_ids)

            if e - s != len(t_ids) or len(t_ids) != len(t_w):
                raise ValueError(
                    f"Cache/target length mismatch at orig_idx={orig_idx} ({r['id']}): "
                    f"cache={e - s}, target_ids={len(t_ids)}, weights={len(t_w)}"
                )
            if seq_len > max_seq_len:
                raise ValueError(
                    f"Sequence {r['id']} has length {seq_len} > max_seq_len={max_seq_len}"
                )

            self.examples.append(
                {
                    "orig_idx": orig_idx,
                    "id": r["id"],
                    "source": r["source"],
                    "query": r.get("query", ""),
                    "tools": r.get("tools", []),
                    "tool_calls": r.get("tool_calls", []),
                    "prompt_text": r["prompt_text"],
                    "target_text": r["target_text"],
                    "prompt_ids": p_ids,
                    "target_ids": t_ids,
                    "target_weights": t_w,
                    "cache_start": s,
                    "cache_end": e,
                    "is_irrelevance": r["source"] == "xlam_irrelevance",
                    "seq_len": seq_len,
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Pooled length-bucketed batch sampler that remixes batches across epochs."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        pool_batches: int = 50,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if pool_batches <= 0:
            raise ValueError(f"pool_batches must be > 0, got {pool_batches}")
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.pool_batches = pool_batches
        self.drop_last = drop_last
        self.epoch = 0
        self._skip_batches = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._skip_batches = 0

    def set_state(self, epoch: int, skip_batches: int = 0) -> None:
        self.epoch = int(epoch)
        self._skip_batches = max(0, int(skip_batches))

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        pool_size = self.pool_batches * self.batch_size
        batches: list[list[int]] = []
        for pool_start in range(0, len(indices), pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for start in range(0, len(pool), self.batch_size):
                batches.append(pool[start : start + self.batch_size])

        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        rng.shuffle(batches)
        skip = self._skip_batches
        self._skip_batches = 0
        if skip > 0:
            yield from batches[skip:]
        else:
            yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class DistillCollator:
    """Pads batches to a multiple of 64 (<= max_seq_len) and aligns cache rows with labels."""

    def __init__(
        self,
        pad_token_id: int,
        topk_ids: np.ndarray,
        topk_logprobs: np.ndarray,
        pad_to_multiple_of: int = 64,
        max_seq_len: int = 1344,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.topk_ids = topk_ids
        self.topk_logprobs = topk_logprobs
        self.pad_to_multiple_of = pad_to_multiple_of
        self.max_seq_len = max_seq_len

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        bsz = len(batch)
        raw_max = max(item["seq_len"] for item in batch)
        if self.pad_to_multiple_of > 1:
            padded_len = (
                (raw_max + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of
            ) * self.pad_to_multiple_of
        else:
            padded_len = raw_max
        padded_len = min(self.max_seq_len, padded_len)
        if padded_len < raw_max:
            raise ValueError(f"Batch max length {raw_max} exceeds max_seq_len={self.max_seq_len}")

        k = int(self.topk_ids.shape[1])
        input_ids = torch.full((bsz, padded_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, padded_len), dtype=torch.long)
        labels = torch.full((bsz, padded_len), -100, dtype=torch.long)
        target_weights = torch.ones((bsz, padded_len), dtype=torch.float32)
        batch_topk_ids = torch.zeros((bsz, padded_len, k), dtype=torch.long)
        batch_topk_lps = torch.zeros((bsz, padded_len, k), dtype=torch.float32)
        is_irrelevance = torch.zeros((bsz,), dtype=torch.bool)

        for b, item in enumerate(batch):
            p_ids = item["prompt_ids"]
            t_ids = item["target_ids"]
            t_w = item["target_weights"]
            p_len = len(p_ids)
            t_len = len(t_ids)
            tot = p_len + t_len

            input_ids[b, :p_len] = torch.tensor(p_ids, dtype=torch.long)
            input_ids[b, p_len:tot] = torch.tensor(t_ids, dtype=torch.long)
            attention_mask[b, :tot] = 1
            labels[b, p_len:tot] = torch.tensor(t_ids, dtype=torch.long)
            target_weights[b, p_len:tot] = torch.tensor(t_w, dtype=torch.float32)

            s, e = item["cache_start"], item["cache_end"]
            batch_topk_ids[b, p_len:tot] = torch.from_numpy(
                np.array(self.topk_ids[s:e], dtype=np.int64, copy=True)
            )
            batch_topk_lps[b, p_len:tot] = torch.from_numpy(
                np.array(self.topk_logprobs[s:e], dtype=np.float32, copy=True)
            )
            is_irrelevance[b] = bool(item["is_irrelevance"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_weights": target_weights,
            "topk_ids": batch_topk_ids,
            "topk_logprobs": batch_topk_lps,
            "is_irrelevance": is_irrelevance,
            "ids": [item["id"] for item in batch],
            "orig_indices": [item["orig_idx"] for item in batch],
        }


def verify_batch_cache_alignment(
    batch: dict[str, Any],
    offsets: np.ndarray,
    raw_topk_ids: np.ndarray,
    raw_topk_logprobs: np.ndarray,
    vocab_size: int = 151936,
) -> None:
    """Verify per-token cache placement at label positions and check zero-KL on matched logits."""
    labels = batch["labels"]
    bsz, seq_len = labels.shape
    synth_logits = torch.full((bsz, seq_len, vocab_size), -40.0, dtype=torch.float32)

    for b, orig_idx in enumerate(batch["orig_indices"]):
        s, e = int(offsets[orig_idx]), int(offsets[orig_idx + 1])
        sup = torch.where(labels[b] != -100)[0]
        if len(sup) != e - s:
            raise AssertionError(
                f"Supervised token count {len(sup)} != cache span {e - s} for orig_idx={orig_idx}"
            )
        expected_ids = torch.from_numpy(np.array(raw_topk_ids[s:e], dtype=np.int64, copy=True))
        expected_lps = torch.from_numpy(
            np.array(raw_topk_logprobs[s:e], dtype=np.float32, copy=True)
        )
        if not torch.equal(batch["topk_ids"][b, sup], expected_ids):
            raise AssertionError(f"topk_ids mismatch at orig_idx={orig_idx}")
        if not torch.allclose(batch["topk_logprobs"][b, sup], expected_lps, atol=1e-6):
            raise AssertionError(f"topk_logprobs mismatch at orig_idx={orig_idx}")

        # Populate student logits at t - 1 to match teacher distribution stored at label position t
        for j, t_pos in enumerate(sup.tolist()):
            assert t_pos >= 1, "Supervised label cannot sit at index 0"
            ids_j = expected_ids[j]
            lps_j = expected_lps[j]
            p_top = lps_j.exp()
            p_top = p_top / p_top.sum().clamp(min=1.0)
            p_tail = max(0.0, 1.0 - float(p_top.sum().item()))

            # Place uniform tail probability on remaining vocabulary IDs
            tail_mask = torch.ones((vocab_size,), dtype=torch.bool)
            tail_mask[ids_j] = False
            n_tail = int(tail_mask.sum().item())
            if p_tail > 0.0 and n_tail > 0:
                synth_logits[b, t_pos - 1, tail_mask] = float(
                    np.log(max(p_tail / n_tail, 1e-30))
                )
            synth_logits[b, t_pos - 1, ids_j] = torch.log(p_top.clamp(min=1e-30))

    tool_mask = ~batch["is_irrelevance"]
    if bool(tool_mask.any()):
        out_ok = compute_distill_loss(
            logits=synth_logits[tool_mask],
            labels=batch["labels"][tool_mask],
            target_weights=batch["target_weights"][tool_mask],
            topk_ids=batch["topk_ids"][tool_mask],
            topk_logprobs=batch["topk_logprobs"][tool_mask],
            is_irrelevance=batch["is_irrelevance"][tool_mask],
            ce_weight=1.0,
            kl_weight=1.0,
            temperature=1.0,
        )
        assert out_ok.kl.item() < 1e-4, f"Expected near-zero KL on aligned cache, got {out_ok.kl.item()}"

        # Shifting cache left by 1 along sequence axis must immediately break alignment
        shifted_ids = torch.roll(batch["topk_ids"][tool_mask], shifts=-1, dims=1)
        out_bad = compute_distill_loss(
            logits=synth_logits[tool_mask],
            labels=batch["labels"][tool_mask],
            target_weights=batch["target_weights"][tool_mask],
            topk_ids=shifted_ids,
            topk_logprobs=batch["topk_logprobs"][tool_mask],
            is_irrelevance=batch["is_irrelevance"][tool_mask],
            ce_weight=1.0,
            kl_weight=1.0,
            temperature=1.0,
        )
        assert out_bad.kl.item() > 0.1, f"Expected misaligned cache to raise KL, got {out_bad.kl.item()}"
