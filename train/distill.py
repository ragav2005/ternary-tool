"""Stage 2 distillation & baseline runner for variants C (FP16 KL+CE), E (Ternary CE), and F (Ternary KL+CE)."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3ForCausalLM

from model import BitLinear, export_ternary_checkpoint, load_ternary, patch_qwen3
from train.config import TrainConfig
from train.dev_eval import evaluate_dev
from train.distill_data import DistillCollator, DistillDataset, LengthBucketBatchSampler
from train.engine import bitlinear_diagnostics, build_optimizer, resolve_amp_dtype
from train.loss import compute_distill_loss
from train.run_card import write_run_card


@dataclass
class DistillConfig:
    run_name: str = "F-seed42"
    variant: str = "F"  # "C" (FP16 KL+CE), "E" (Ternary CE), "F" (Ternary KL+CE)
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    init_checkpoint: str | None = None
    train_jsonl: str = "data/processed/week6_v1/train.jsonl"
    cache_dir: str = "data/processed/week7_teacher_cache"
    split_path: str = "data/splits/week6_v1_split.json"
    max_seq_len: int = 1344
    epochs: float = 3.0
    max_steps: int | None = None
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float | None = None  # Defaults to 2e-5 for C and 2e-4 for E/F when None
    subln_lr_mult: float = 2.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    ce_weight: float = 1.0
    kl_weight: float = 0.5
    temperature: float = 1.0
    amp_dtype: str = "bf16"
    grad_checkpointing: bool = True
    eval_every_steps: int = 150
    eval_grammar: bool = False
    dev_batch_size: int = 8
    dev_gen_batch_size: int = 32
    dev_max_new_tokens: int = 192
    log_every_steps: int = 10
    seed: int = 42
    output_dir: str = "checkpoints/F-seed42"
    wandb_project: str = "ternary-tool"
    wandb_mode: str = "offline"
    hourly_rate_usd: float = 0.71
    inr_per_usd: float = 94.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_variant_model(cfg: DistillConfig) -> Qwen3ForCausalLM:
    variant = cfg.variant.upper()
    if variant == "C":
        if cfg.init_checkpoint:
            return Qwen3ForCausalLM.from_pretrained(cfg.init_checkpoint, dtype=torch.float32)
        return Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32)

    if variant not in ("E", "F"):
        raise ValueError(f"Unknown variant {cfg.variant!r}; expected 'C', 'E', or 'F'")

    if cfg.init_checkpoint:
        ckpt_path = Path(cfg.init_checkpoint)
        if ckpt_path.is_file():
            base = Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32)
            model = patch_qwen3(base)
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = raw["model_state"] if "model_state" in raw else raw
            model.load_state_dict(state, strict=True)
        else:
            model = load_ternary(ckpt_path, dtype=torch.float32, device="cpu")
    else:
        base = Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32)
        model = patch_qwen3(base)

    for m in model.modules():
        if isinstance(m, BitLinear) and m.weights_snapped:
            raise ValueError(
                f"Checkpoint {cfg.init_checkpoint} holds snapped ternary weights; "
                "load FP32 shadow weights (best_hf) for Stage 2 training."
            )
    return model


def _build_fp16_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def _lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _init_wandb(cfg: DistillConfig, resolved_config: dict[str, Any]):
    if cfg.wandb_mode == "disabled":
        return None
    try:
        import wandb

        return wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            mode=cfg.wandb_mode,
            config=resolved_config,
        )
    except Exception:
        return None


def run_distill(cfg: DistillConfig, tokenizer=None) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    variant = cfg.variant.upper()
    if variant not in ("C", "E", "F"):
        raise ValueError(f"Unknown variant {cfg.variant!r}; expected 'C', 'E', or 'F'")

    # Variant C (FP16 ceiling) and Variant F (Ternary) share the identical KL+CE loss;
    # Variant E is the CE-only ternary ablation.
    effective_kl_weight = 0.0 if variant == "E" else float(cfg.kl_weight)
    effective_lr = float(cfg.lr) if cfg.lr is not None else (2e-5 if variant == "C" else 2e-4)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(cfg.amp_dtype, device)
    use_amp = device.type == "cuda" and amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    train_ds = DistillDataset(
        train_jsonl=cfg.train_jsonl,
        cache_dir=cfg.cache_dir,
        split_path=cfg.split_path,
        split="train",
        max_seq_len=cfg.max_seq_len,
    )
    dev_ds = DistillDataset(
        train_jsonl=cfg.train_jsonl,
        cache_dir=cfg.cache_dir,
        split_path=cfg.split_path,
        split="dev",
        max_seq_len=cfg.max_seq_len,
    )

    sampler = LengthBucketBatchSampler(
        lengths=[ex["seq_len"] for ex in train_ds.examples],
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        pool_batches=50,
    )
    collator = DistillCollator(
        pad_token_id=pad_id,
        topk_ids=train_ds.topk_ids,
        topk_logprobs=train_ds.topk_logprobs,
        pad_to_multiple_of=64,
        max_seq_len=cfg.max_seq_len,
    )

    steps_per_epoch = max(1, math.ceil(len(sampler) / cfg.grad_accum_steps))
    total_steps = (
        int(cfg.max_steps)
        if cfg.max_steps is not None
        else max(1, math.ceil(steps_per_epoch * cfg.epochs))
    )
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    model = _load_variant_model(cfg).to(device=device, dtype=torch.float32)
    if cfg.grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if variant == "C":
        optimizer = _build_fp16_optimizer(model, lr=effective_lr, weight_decay=cfg.weight_decay)
        base_lrs = [effective_lr, effective_lr]
    else:
        opt_cfg = TrainConfig(
            lr=effective_lr,
            subln_lr_mult=cfg.subln_lr_mult,
            weight_decay=cfg.weight_decay,
        )
        optimizer = build_optimizer(model, opt_cfg)
        base_lrs = [effective_lr, effective_lr, effective_lr * cfg.subln_lr_mult]

    assert len(optimizer.param_groups) == len(base_lrs), (
        f"Expected {len(base_lrs)} optimizer param groups, got {len(optimizer.param_groups)}"
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == "fp16"))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_hf_dir = out_dir / "best_hf"
    best_snapped_dir = out_dir / "best_snapped"
    metrics_jsonl = out_dir / "metrics.jsonl"
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    resolved_cfg = {
        **cfg.to_dict(),
        "variant": variant,
        "lr": effective_lr,
        "kl_weight": effective_kl_weight,
    }
    wb_run = _init_wandb(cfg, resolved_cfg)

    epoch = 0
    sampler.set_epoch(epoch)
    batch_iter = iter(sampler)

    def next_micro_batch() -> dict[str, Any]:
        nonlocal epoch, batch_iter
        try:
            idxs = next(batch_iter)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            batch_iter = iter(sampler)
            idxs = next(batch_iter)
        return collator([train_ds[i] for i in idxs])

    prev_signs: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []
    best_dev_ast_acc = -1.0
    best_dev_ce = float("inf")
    best_step = 0
    best_dev_metrics: dict[str, float] = {}
    tokens_seen = 0
    timed_tokens = 0
    timed_sec = 0.0

    model.train()
    with metrics_jsonl.open("a", encoding="utf-8", buffering=1) as log_f:
        for step in range(1, total_steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_step = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            lr_mult = _lr_scale(step - 1, total_steps, warmup_steps)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * lr_mult

            micro_batches = [next_micro_batch() for _ in range(cfg.grad_accum_steps)]
            step_ce_tokens = sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in micro_batches)
            step_kl_tokens = sum(
                int(((mb["labels"][:, 1:] != -100) & (~mb["is_irrelevance"][:, None])).sum().item())
                for mb in micro_batches
            )

            ce_weighted_sum = 0.0
            kl_weighted_sum = 0.0
            step_input_tokens = 0

            for mb in micro_batches:
                input_ids = mb["input_ids"].to(device)
                attention_mask = mb["attention_mask"].to(device)
                labels = mb["labels"].to(device)
                weights = mb["target_weights"].to(device)
                topk_ids = mb["topk_ids"].to(device)
                topk_lps = mb["topk_logprobs"].to(device)
                is_irrel = mb["is_irrelevance"].to(device)

                step_input_tokens += int(attention_mask.sum().item())

                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                    bd = compute_distill_loss(
                        logits=logits,
                        labels=labels,
                        target_weights=weights,
                        topk_ids=topk_ids,
                        topk_logprobs=topk_lps,
                        is_irrelevance=is_irrel,
                        ce_weight=cfg.ce_weight,
                        kl_weight=effective_kl_weight,
                        temperature=cfg.temperature,
                    )
                    ce_scale = bd.num_ce_tokens / max(1, step_ce_tokens)
                    kl_scale = bd.num_kl_tokens / max(1, step_kl_tokens)
                    scaled_loss = (cfg.ce_weight * bd.ce * ce_scale) + (
                        effective_kl_weight * bd.kl * kl_scale
                    )

                scaler.scale(scaled_loss).backward()
                ce_weighted_sum += float(bd.ce.item()) * bd.num_ce_tokens
                kl_weighted_sum += float(bd.kl.item()) * bd.num_kl_tokens

            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
            diag = bitlinear_diagnostics(model, prev_signs) if variant != "C" else {}
            scaler.step(optimizer)
            scaler.update()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - t_step)
            tokens_seen += step_input_tokens
            if step > 1 or total_steps <= 2:
                timed_tokens += step_input_tokens
                timed_sec += dt

            step_ce = ce_weighted_sum / max(1, step_ce_tokens)
            step_kl = kl_weighted_sum / max(1, step_kl_tokens) if step_kl_tokens > 0 else 0.0
            step_total = cfg.ce_weight * step_ce + effective_kl_weight * step_kl

            row_log: dict[str, Any] = {
                "step": step,
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "loss_total": step_total,
                "loss_ce": step_ce,
                "loss_kl": step_kl,
                "num_ce_tokens": step_ce_tokens,
                "num_kl_tokens": step_kl_tokens,
                "grad_norm": grad_norm,
                "ternary_flip_rate": diag.get("ternary_flip_rate", 0.0),
                "tokens_per_sec": step_input_tokens / dt,
            }

            is_last = step == total_steps
            if step % cfg.eval_every_steps == 0 or is_last:
                dev_metrics = evaluate_dev(
                    model=model,
                    tokenizer=tokenizer,
                    dev_ds=dev_ds,
                    device=device,
                    amp_dtype=amp_dtype,
                    batch_size=cfg.dev_batch_size,
                    gen_batch_size=cfg.dev_gen_batch_size,
                    max_new_tokens=cfg.dev_max_new_tokens,
                    eval_grammar=cfg.eval_grammar,
                )
                row_log.update(dev_metrics)

                ast_acc = dev_metrics["dev_ast_acc"]
                d_ce = dev_metrics["dev_ce"]
                if ast_acc > best_dev_ast_acc or (math.isclose(ast_acc, best_dev_ast_acc) and d_ce < best_dev_ce):
                    best_dev_ast_acc = ast_acc
                    best_dev_ce = d_ce
                    best_step = step
                    best_dev_metrics = dict(dev_metrics)
                    model.save_pretrained(best_hf_dir, safe_serialization=True)
                    if variant != "C":
                        export_ternary_checkpoint(model, best_snapped_dir)

            history.append(row_log)
            log_f.write(json.dumps(row_log) + "\n")
            log_f.flush()
            if wb_run is not None:
                wb_run.log(row_log, step=step)

            if step % cfg.log_every_steps == 0 or is_last:
                dev_msg = (
                    f" | dev_ast={row_log['dev_ast_acc']:.4f} dev_ce={row_log['dev_ce']:.4f} "
                    f"notool={row_log['dev_first_tok_notool_acc']:.4f}"
                    if "dev_ast_acc" in row_log
                    else ""
                )
                print(
                    f"[{cfg.run_name}] step={step}/{total_steps} tot={step_total:.4f} "
                    f"ce={step_ce:.4f} kl={step_kl:.4f} flip={row_log['ternary_flip_rate']:.5f}{dev_msg}"
                )

    if wb_run is not None:
        wb_run.finish()

    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    tok_per_sec = timed_tokens / max(1e-6, timed_sec)
    hours = (time.perf_counter() - t0_wall) / 3600.0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    summary = {
        "variant": variant,
        "stage": "distill",
        "gpu_name": gpu_name,
        "hourly_rate_usd": cfg.hourly_rate_usd,
        "inr_per_usd": cfg.inr_per_usd,
        "hours": hours,
        "seed": cfg.seed,
        "lr": effective_lr,
        "subln_lr_mult": cfg.subln_lr_mult if variant != "C" else 1.0,
        "ce_weight": cfg.ce_weight,
        "kl_weight": effective_kl_weight,
        "temperature": cfg.temperature,
        "max_seq_len": cfg.max_seq_len,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": tok_per_sec,
        "peak_vram_gb": peak_vram_gb,
        "best_step": best_step,
        "best_checkpoint_dir": str(best_hf_dir),
        "best_snapped_dir": str(best_snapped_dir) if variant != "C" else None,
        "metrics": best_dev_metrics,
    }
    record = write_run_card(cfg.run_name, summary)
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_args(argv: list[str] | None = None) -> DistillConfig:
    p = argparse.ArgumentParser(description="Stage 2 distillation & baseline trainer (C, E, F)")
    p.add_argument("--run-name", default=DistillConfig.run_name)
    p.add_argument("--variant", choices=["C", "E", "F", "c", "e", "f"], default=DistillConfig.variant)
    p.add_argument("--model", dest="model_name_or_path", default=DistillConfig.model_name_or_path)
    p.add_argument("--init-checkpoint", default=DistillConfig.init_checkpoint)
    p.add_argument("--train-jsonl", default=DistillConfig.train_jsonl)
    p.add_argument("--cache-dir", default=DistillConfig.cache_dir)
    p.add_argument("--split-path", default=DistillConfig.split_path)
    p.add_argument("--max-seq-len", type=int, default=DistillConfig.max_seq_len)
    p.add_argument("--epochs", type=float, default=DistillConfig.epochs)
    p.add_argument("--max-steps", type=int, default=DistillConfig.max_steps)
    p.add_argument("--batch-size", type=int, default=DistillConfig.batch_size)
    p.add_argument("--grad-accum-steps", type=int, default=DistillConfig.grad_accum_steps)
    p.add_argument("--lr", type=float, default=DistillConfig.lr)
    p.add_argument("--subln-lr-mult", type=float, default=DistillConfig.subln_lr_mult)
    p.add_argument("--weight-decay", type=float, default=DistillConfig.weight_decay)
    p.add_argument("--warmup-ratio", type=float, default=DistillConfig.warmup_ratio)
    p.add_argument("--max-grad-norm", type=float, default=DistillConfig.max_grad_norm)
    p.add_argument("--ce-weight", type=float, default=DistillConfig.ce_weight)
    p.add_argument("--kl-weight", type=float, default=DistillConfig.kl_weight)
    p.add_argument("--temperature", type=float, default=DistillConfig.temperature)
    p.add_argument("--amp-dtype", choices=["bf16", "fp16", "fp32"], default=DistillConfig.amp_dtype)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--eval-every-steps", type=int, default=DistillConfig.eval_every_steps)
    p.add_argument("--eval-grammar", action="store_true")
    p.add_argument("--dev-batch-size", type=int, default=DistillConfig.dev_batch_size)
    p.add_argument("--dev-gen-batch-size", type=int, default=DistillConfig.dev_gen_batch_size)
    p.add_argument("--dev-max-new-tokens", type=int, default=DistillConfig.dev_max_new_tokens)
    p.add_argument("--log-every-steps", type=int, default=DistillConfig.log_every_steps)
    p.add_argument("--seed", type=int, default=DistillConfig.seed)
    p.add_argument("--output-dir", default=DistillConfig.output_dir)
    p.add_argument("--wandb-project", default=DistillConfig.wandb_project)
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=DistillConfig.wandb_mode)
    p.add_argument("--hourly-rate-usd", type=float, default=DistillConfig.hourly_rate_usd)
    p.add_argument("--inr-per-usd", type=float, default=DistillConfig.inr_per_usd)
    args = p.parse_args(argv)
    return DistillConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    summary = run_distill(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
