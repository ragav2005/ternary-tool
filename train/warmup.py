"""Stage 1 continued pre-training warm-up on packed uint32 shards with exact stream resume."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from model import export_ternary_checkpoint, patch_qwen3
from train.config import TrainConfig
from train.dev_eval import evaluate_shard_ppl
from train.engine import bitlinear_diagnostics, build_optimizer, estimate_phase4_hours, resolve_amp_dtype
from train.run_card import write_run_card


@dataclass
class WarmupConfig:
    run_name: str = "stage1-warmup"
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    shard_dir: str = "data/warmup_0.5b"
    val_sequences: int = 1000
    target_tokens: int = 497_950_720
    batch_size: int = 2
    grad_accum_steps: int = 8
    lr: float = 3e-4
    subln_lr_mult: float = 2.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    pos_chunk_size: int = 256
    amp_dtype: str = "bf16"
    grad_checkpointing: bool = True
    eval_fp16_baseline: bool = True
    eval_every_tokens: int = 50_000_000
    save_every_minutes: float = 30.0
    save_every_steps: int | None = None
    log_every_steps: int = 25
    seed: int = 42
    output_dir: str = "checkpoints/stage1-warmup"
    resume: bool = True
    wandb_project: str = "ternary-tool"
    wandb_mode: str = "offline"
    hourly_rate_usd: float = 0.71
    inr_per_usd: float = 94.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PackedShardStream:
    """Deterministic uint32 shard reader with held-out tail validation slice and exact cursor."""

    def __init__(self, shard_dir: str | Path, val_sequences: int = 1000) -> None:
        self.shard_paths = sorted(Path(shard_dir).glob("shard_*.npy"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shard_*.npy files found in {shard_dir}")

        self.shards = [np.load(p, mmap_mode="r") for p in self.shard_paths]
        self.seq_len = int(self.shards[0].shape[1])
        for p, arr in zip(self.shard_paths, self.shards):
            if arr.ndim != 2 or arr.shape[1] != self.seq_len:
                raise ValueError(f"Shard {p} has unexpected shape {arr.shape}")

        last_len = int(self.shards[-1].shape[0])
        if val_sequences < 0 or val_sequences >= last_len:
            raise ValueError(
                f"val_sequences={val_sequences} must be in [0, {last_len - 1}] for final shard"
            )

        self.val_sequences = val_sequences
        self.val_data = (
            np.asarray(self.shards[-1][-val_sequences:], dtype=np.int64)
            if val_sequences > 0
            else np.empty((0, self.seq_len), dtype=np.int64)
        )
        self.train_counts = [
            int(arr.shape[0]) - (val_sequences if i == len(self.shards) - 1 else 0)
            for i, arr in enumerate(self.shards)
        ]
        self.total_train_sequences = sum(self.train_counts)
        self.total_train_tokens = self.total_train_sequences * self.seq_len

        self.shard_idx = 0
        self.row_offset = 0
        self.epoch = 0

    def state_dict(self) -> dict[str, int]:
        return {
            "shard_idx": self.shard_idx,
            "row_offset": self.row_offset,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.shard_idx = int(state["shard_idx"])
        self.row_offset = int(state["row_offset"])
        self.epoch = int(state.get("epoch", 0))

    def next_batch(self, batch_size: int) -> torch.Tensor:
        rows: list[np.ndarray] = []
        needed = batch_size
        while needed > 0:
            avail = self.train_counts[self.shard_idx] - self.row_offset
            if avail <= 0:
                self.row_offset = 0
                self.shard_idx += 1
                if self.shard_idx >= len(self.shards):
                    self.shard_idx = 0
                    self.epoch += 1
                continue
            take = min(needed, avail)
            chunk = self.shards[self.shard_idx][self.row_offset : self.row_offset + take]
            rows.append(np.asarray(chunk, dtype=np.int64))
            self.row_offset += take
            needed -= take
        return torch.from_numpy(np.concatenate(rows, axis=0))


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _init_wandb(cfg: WarmupConfig):
    if cfg.wandb_mode == "disabled":
        return None
    try:
        import wandb

        return wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            mode=cfg.wandb_mode,
            config=cfg.to_dict(),
        )
    except Exception:
        return None


def _chunked_causal_ce(
    model: nn.Module,
    batch: torch.Tensor,
    pos_chunk_size: int = 256,
) -> torch.Tensor:
    """Compute shifted causal CE in position chunks to avoid full-sequence FP32 logit spikes."""
    shift_labels = batch[:, 1:]
    seq_t = shift_labels.shape[1]
    base_transformer = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)

    if base_transformer is not None and lm_head is not None and seq_t > pos_chunk_size:
        hidden = base_transformer(input_ids=batch, use_cache=False).last_hidden_state[:, :-1, :]
        ce_sum = hidden.new_zeros((), dtype=torch.float32)
        for t0 in range(0, seq_t, pos_chunk_size):
            t1 = min(t0 + pos_chunk_size, seq_t)
            z_chunk = lm_head(hidden[:, t0:t1, :]).float()
            y_chunk = shift_labels[:, t0:t1]
            ce_sum = ce_sum + F.cross_entropy(
                z_chunk.reshape(-1, z_chunk.size(-1)),
                y_chunk.reshape(-1),
                reduction="sum",
            )
        return ce_sum / float(shift_labels.numel())

    logits = model(input_ids=batch, use_cache=False).logits
    shift_logits = logits[:, :-1, :].float()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="mean",
    )


def _second_half_window_spike(losses: list[float], window: int = 50) -> float:
    """Max increase between consecutive rolling window means in the second half of a run."""
    half = len(losses) // 2
    tail = losses[half:]
    w = window if len(tail) >= 2 * window else max(1, len(tail) // 2)
    if len(tail) < 2 * w:
        return 0.0
    means = [sum(tail[i : i + w]) / float(w) for i in range(len(tail) - w + 1)]
    max_spike = 0.0
    for i in range(len(means) - w):
        max_spike = max(max_spike, means[i + w] - means[i])
    return max_spike


def run_warmup(cfg: WarmupConfig) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(cfg.amp_dtype, device)
    use_amp = device.type == "cuda" and amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    stream = PackedShardStream(cfg.shard_dir, val_sequences=cfg.val_sequences)
    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * stream.seq_len
    total_steps = max(1, math.ceil(cfg.target_tokens / tokens_per_step))
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024**3)
    if free_gb < 18.0:
        print(
            f"[warn] Only {free_gb:.1f} GB free on {out_dir}; atomic 7 GB checkpoints "
            "plus best_hf/best_snapped need ~18 GB free."
        )

    latest_ckpt = out_dir / "checkpoint_latest.pt"
    best_hf_dir = out_dir / "best_hf"
    best_snapped_dir = out_dir / "best_snapped"
    metrics_jsonl = out_dir / "metrics.jsonl"

    fp16_val_ppl: float | None = None
    if cfg.eval_fp16_baseline and stream.val_sequences > 0 and not (cfg.resume and latest_ckpt.exists()):
        base_fp16 = Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32).to(device)
        fp16_val_ppl = evaluate_shard_ppl(
            base_fp16, stream.val_data, device=device, batch_size=cfg.batch_size, amp_dtype=amp_dtype
        )
        del base_fp16
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_model = Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32)
    model = patch_qwen3(base_model).to(device=device, dtype=torch.float32)

    if cfg.grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt_cfg = TrainConfig(
        lr=cfg.lr,
        subln_lr_mult=cfg.subln_lr_mult,
        weight_decay=cfg.weight_decay,
    )
    optimizer = build_optimizer(model, opt_cfg)
    base_lrs = [cfg.lr, cfg.lr, cfg.lr * cfg.subln_lr_mult]
    assert len(optimizer.param_groups) == len(base_lrs), (
        f"Expected {len(base_lrs)} optimizer param groups, got {len(optimizer.param_groups)}"
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == "fp16"))

    start_step = 0
    tokens_seen = 0
    next_eval_tokens = cfg.eval_every_tokens
    best_val_ppl = float("inf")
    best_step = 0
    history: list[dict[str, Any]] = []

    if cfg.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state"])
        stream.load_state_dict(ckpt["stream_state"])
        _restore_rng_state(ckpt["rng_state"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        next_eval_tokens = int(ckpt.get("next_eval_tokens", tokens_seen + cfg.eval_every_tokens))
        best_val_ppl = float(ckpt.get("best_val_ppl", float("inf")))
        best_step = int(ckpt.get("best_step", 0))
        fp16_val_ppl = ckpt.get("fp16_val_ppl", fp16_val_ppl)
        history = list(ckpt.get("history", []))
    elif metrics_jsonl.exists():
        metrics_jsonl.unlink()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wb_run = _init_wandb(cfg)
    prev_signs: dict[str, torch.Tensor] = {}
    timed_tokens = 0
    timed_sec = 0.0
    last_save_wall = time.perf_counter()
    save_interval_sec = max(0.0, cfg.save_every_minutes * 60.0)

    model.train()
    with metrics_jsonl.open("a", encoding="utf-8", buffering=1) as log_f:
        for step in range(start_step + 1, total_steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_step = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            scale = _lr_scale(step - 1, total_steps, warmup_steps)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * scale

            step_loss_sum = 0.0
            step_toks = 0
            for _ in range(cfg.grad_accum_steps):
                batch = stream.next_batch(cfg.batch_size).to(device)
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    ce = _chunked_causal_ce(model, batch, pos_chunk_size=cfg.pos_chunk_size)
                    loss = ce / cfg.grad_accum_steps

                scaler.scale(loss).backward()
                step_loss_sum += float(ce.item())
                step_toks += int(batch.numel())

            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
            diag = bitlinear_diagnostics(model, prev_signs)
            scaler.step(optimizer)
            scaler.update()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            dt = max(1e-6, now - t_step)
            tokens_seen += step_toks
            if step > start_step + 1 or total_steps <= 2:
                timed_tokens += step_toks
                timed_sec += dt

            avg_loss = step_loss_sum / cfg.grad_accum_steps
            row_log: dict[str, Any] = {
                "step": step,
                "tokens_seen": tokens_seen,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": avg_loss,
                "grad_norm": grad_norm,
                "ternary_flip_rate": diag.get("ternary_flip_rate", 0.0),
                "tokens_per_sec": step_toks / dt,
            }

            is_last = step == total_steps
            if stream.val_sequences > 0 and (tokens_seen >= next_eval_tokens or is_last):
                val_ppl = evaluate_shard_ppl(
                    model, stream.val_data, device=device, batch_size=cfg.batch_size, amp_dtype=amp_dtype
                )
                row_log["val_ppl"] = val_ppl
                while next_eval_tokens <= tokens_seen:
                    next_eval_tokens += cfg.eval_every_tokens
                if val_ppl < best_val_ppl:
                    best_val_ppl = val_ppl
                    best_step = step
                    model.save_pretrained(best_hf_dir, safe_serialization=True)
                    export_ternary_checkpoint(model, best_snapped_dir)

            history.append(row_log)
            log_f.write(json.dumps(row_log) + "\n")
            log_f.flush()
            if wb_run is not None:
                wb_run.log(row_log, step=step)

            if step % cfg.log_every_steps == 0 or is_last:
                ppl_msg = f" | val_ppl={row_log['val_ppl']:.2f}" if "val_ppl" in row_log else ""
                print(
                    f"[{cfg.run_name}] step={step}/{total_steps} tokens={tokens_seen:,} "
                    f"loss={avg_loss:.4f} flip={row_log['ternary_flip_rate']:.5f} "
                    f"tok/s={row_log['tokens_per_sec']:.0f}{ppl_msg}"
                )

            due_by_time = save_interval_sec > 0.0 and (now - last_save_wall) >= save_interval_sec
            due_by_step = cfg.save_every_steps is not None and (step % cfg.save_every_steps == 0)
            if due_by_time or due_by_step or is_last:
                if not best_hf_dir.exists():
                    best_step = step
                    model.save_pretrained(best_hf_dir, safe_serialization=True)
                    export_ternary_checkpoint(model, best_snapped_dir)
                _save_atomic_checkpoint(
                    latest_ckpt,
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "next_eval_tokens": next_eval_tokens,
                        "best_val_ppl": best_val_ppl,
                        "best_step": best_step,
                        "fp16_val_ppl": fp16_val_ppl,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scaler_state": scaler.state_dict() if scaler.is_enabled() else {},
                        "stream_state": stream.state_dict(),
                        "rng_state": _capture_rng_state(),
                        "history": history,
                    },
                )
                last_save_wall = time.perf_counter()

    if wb_run is not None:
        wb_run.finish()

    tok_per_sec = timed_tokens / max(1e-6, timed_sec)
    hours = (time.perf_counter() - t0_wall) / 3600.0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    max_second_half_spike = _second_half_window_spike(
        [h["train_loss"] for h in history], window=50
    )
    proj = estimate_phase4_hours(
        tok_per_sec, {"warmup_500M": 500_000_000, "warmup_250M": 250_000_000, "distill_15M": 15_000_000}
    )

    metrics = {
        "final_train_loss": history[-1]["train_loss"],
        "best_val_ppl": None if math.isinf(best_val_ppl) else best_val_ppl,
        "fp16_base_val_ppl": fp16_val_ppl,
        "max_second_half_spike": max_second_half_spike,
        "projected_hours": proj,
    }
    summary = {
        "variant": "STAGE1_WARMUP",
        "stage": "warmup",
        "gpu_name": gpu_name,
        "hourly_rate_usd": cfg.hourly_rate_usd,
        "inr_per_usd": cfg.inr_per_usd,
        "hours": hours,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "subln_lr_mult": cfg.subln_lr_mult,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": tok_per_sec,
        "peak_vram_gb": peak_vram_gb,
        "best_step": best_step,
        "best_checkpoint_dir": str(best_hf_dir),
        "best_snapped_dir": str(best_snapped_dir),
        "metrics": metrics,
    }
    record = write_run_card(cfg.run_name, summary)
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_args(argv: list[str] | None = None) -> WarmupConfig:
    p = argparse.ArgumentParser(description="Stage 1 continued pre-training warm-up for ternary Qwen3-0.6B")
    p.add_argument("--run-name", default=WarmupConfig.run_name)
    p.add_argument("--model", dest="model_name_or_path", default=WarmupConfig.model_name_or_path)
    p.add_argument("--shard-dir", default=WarmupConfig.shard_dir)
    p.add_argument("--val-sequences", type=int, default=WarmupConfig.val_sequences)
    p.add_argument("--target-tokens", type=int, default=WarmupConfig.target_tokens)
    p.add_argument("--batch-size", type=int, default=WarmupConfig.batch_size)
    p.add_argument("--grad-accum-steps", type=int, default=WarmupConfig.grad_accum_steps)
    p.add_argument("--lr", type=float, default=WarmupConfig.lr)
    p.add_argument("--subln-lr-mult", type=float, default=WarmupConfig.subln_lr_mult)
    p.add_argument("--weight-decay", type=float, default=WarmupConfig.weight_decay)
    p.add_argument("--warmup-ratio", type=float, default=WarmupConfig.warmup_ratio)
    p.add_argument("--max-grad-norm", type=float, default=WarmupConfig.max_grad_norm)
    p.add_argument("--pos-chunk-size", type=int, default=WarmupConfig.pos_chunk_size)
    p.add_argument("--amp-dtype", choices=["bf16", "fp16", "fp32"], default=WarmupConfig.amp_dtype)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-eval-fp16-baseline", dest="eval_fp16_baseline", action="store_false")
    p.add_argument("--eval-every-tokens", type=int, default=WarmupConfig.eval_every_tokens)
    p.add_argument("--save-every-minutes", type=float, default=WarmupConfig.save_every_minutes)
    p.add_argument("--save-every-steps", type=int, default=WarmupConfig.save_every_steps)
    p.add_argument("--log-every-steps", type=int, default=WarmupConfig.log_every_steps)
    p.add_argument("--seed", type=int, default=WarmupConfig.seed)
    p.add_argument("--output-dir", default=WarmupConfig.output_dir)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--wandb-project", default=WarmupConfig.wandb_project)
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=WarmupConfig.wandb_mode)
    p.add_argument("--hourly-rate-usd", type=float, default=WarmupConfig.hourly_rate_usd)
    p.add_argument("--inr-per-usd", type=float, default=WarmupConfig.inr_per_usd)
    args = p.parse_args(argv)
    return WarmupConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    summary = run_warmup(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
