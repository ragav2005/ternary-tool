from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from model import BitLinear, SubLN, absmean_quantize_weights, export_ternary_checkpoint
from .config import TrainConfig
from .data import collate_padded


def build_optimizer(model: nn.Module, cfg: TrainConfig, fused: bool = False) -> torch.optim.AdamW:

    decay_params = []
    no_decay_params = []
    subln_params = []

    subln_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, SubLN)
        for p in m.parameters()
    }

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.dtype == torch.float32, f"Expected FP32 shadow weight for {name}, got {p.dtype}"
        if id(p) in subln_param_ids:
            subln_params.append(p)
        elif p.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "lr": cfg.lr, "weight_decay": 0.0},
        {"params": subln_params, "lr": cfg.lr * cfg.subln_lr_mult, "weight_decay": 0.0},
    ]
    all_params = decay_params + no_decay_params + subln_params
    use_fused = bool(fused) and bool(all_params) and all(p.is_cuda for p in all_params)
    kwargs: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8}
    if use_fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs)


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _init_wandb(cfg: TrainConfig):
    if cfg.wandb_mode == "disabled":
        return None
    try:
        import wandb

        return wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            mode=cfg.wandb_mode,
            config=cfg.to_dict(),
        )
    except Exception as exc:
        print(f"[warn] W&B unavailable ({exc}); continuing with local JSON metrics.")
        return None


def resolve_amp_dtype(requested: str, device: torch.device) -> str:

    if device.type != "cuda" or requested != "bf16":
        return requested
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return "bf16"
    print(f"[info] {torch.cuda.get_device_name(device)} has no native BF16; using FP16 + GradScaler")
    return "fp16"


def estimate_phase4_hours(tokens_per_sec: float, budgets: dict[str, int]) -> dict[str, float]:

    if tokens_per_sec <= 0:
        return {k: float("inf") for k in budgets}
    return {k: round(v / tokens_per_sec / 3600.0, 2) for k, v in budgets.items()}


@torch.no_grad()
def bitlinear_diagnostics(
    model: nn.Module,
    prev_signs: dict[str, torch.Tensor],
    cpu_cache: bool = False,
) -> dict[str, float]:

    grad_sq_t: dict[str, torch.Tensor] = {}
    flipped_gpu: torch.Tensor | None = None
    flipped_cpu = 0
    total = 0
    for name, m in model.named_modules():
        if not isinstance(m, BitLinear):
            continue
        kind = name.rsplit(".", 1)[-1]
        if m.weight.grad is not None:
            sq = m.weight.grad.float().pow(2).sum()
            grad_sq_t[kind] = sq if kind not in grad_sq_t else grad_sq_t[kind] + sq
        w_q, gamma = absmean_quantize_weights(m.weight)
        signs = torch.round(w_q.float() / gamma).to(torch.int8)
        if cpu_cache:
            signs = signs.cpu()
            if name in prev_signs:
                flipped_cpu += int((signs != prev_signs[name]).sum().item())
                total += signs.numel()
            prev_signs[name] = signs
        else:
            if name in prev_signs:
                fl = (signs != prev_signs[name]).sum()
                flipped_gpu = fl if flipped_gpu is None else flipped_gpu + fl
                total += signs.numel()
            prev_signs[name] = signs
    out = {f"grad_norm/{k}": float(v.item()) ** 0.5 for k, v in grad_sq_t.items()}
    if total:
        flipped = flipped_cpu if cpu_cache else int(flipped_gpu.item())
        out["ternary_flip_rate"] = flipped / total
    return out


def train_overfit(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    cfg: TrainConfig,
) -> dict[str, Any]:

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=torch.float32)

    if cfg.grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    optimizer = build_optimizer(model, cfg)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=lambda b: collate_padded(b, pad_id),
    )

    amp_dtype = resolve_amp_dtype(cfg.amp_dtype, device)
    use_amp = device.type == "cuda" and amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == "fp16"))
    prev_signs: dict[str, torch.Tensor] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wb_run = _init_wandb(cfg)

    model.train()
    data_iter = iter(loader)
    history: list[dict[str, Any]] = []
    timed_tokens, timed_seconds, timing_skip = 0, 0.0, min(5, cfg.max_steps - 1)
    tok_per_sec = 0.0
    loss_window = max(1, math.ceil(len(loader) / max(1, cfg.grad_accum_steps)))
    recent_losses: list[float] = []
    best_avg_loss = float("inf")
    best_step = 0
    best_state_path = out_dir / "best_state.pt"

    for step in range(1, cfg.max_steps + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_tokens = 0

        lr_scale = _lr_multiplier(step - 1, cfg.max_steps, cfg.warmup_steps)
        base_lrs = [cfg.lr, cfg.lr, cfg.lr * cfg.subln_lr_mult]
        for pg, base_lr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = base_lr * lr_scale

        for _ in range(cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            batch = {k: v.to(device) for k, v in batch.items()}
            step_tokens += int(batch["attention_mask"].sum().item())

            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss / cfg.grad_accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss += float(loss.item())

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
        diag = (
            bitlinear_diagnostics(model, prev_signs)
            if (step == 1 or step % cfg.log_every == 0)
            else {}
        )

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if step > timing_skip:
            timed_tokens += step_tokens
            timed_seconds += time.perf_counter() - t_step
            tok_per_sec = timed_tokens / max(timed_seconds, 1e-6)
        peak_vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )

        recent_losses.append(step_loss)
        if len(recent_losses) > loss_window:
            recent_losses.pop(0)
        avg_loss = sum(recent_losses) / len(recent_losses)
        if (step >= loss_window or step == cfg.max_steps) and (
            step % cfg.log_every == 0 or step == cfg.max_steps
        ):
            if avg_loss < best_avg_loss:
                best_avg_loss = avg_loss
                best_step = step
                torch.save(model.state_dict(), best_state_path)

        record = {
            "step": step,
            "loss": round(step_loss, 6),
            "lr": optimizer.param_groups[0]["lr"],
            "grad_norm": round(grad_norm, 4),
            "tokens_per_sec": round(tok_per_sec, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            **diag,
        }
        history.append(record)

        if wb_run is not None:
            wb_run.log(record, step=step)

        if step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps:
            print(
                f"step {step:4d}/{cfg.max_steps} | loss={step_loss:.5f} | "
                f"gnorm={grad_norm:.3f} | tok/s={tok_per_sec:.0f} | vram={peak_vram_gb:.2f}GB"
                + (f" | flips={diag['ternary_flip_rate']:.2e}" if "ternary_flip_rate" in diag else "")
            )

        if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.max_steps:
            ckpt_path = out_dir / f"checkpoint-{step}"
            model.save_pretrained(ckpt_path, safe_serialization=True)
            tokenizer.save_pretrained(ckpt_path)

    final_ckpt = out_dir / "final-shadow"
    model.save_pretrained(final_ckpt, safe_serialization=True)
    tokenizer.save_pretrained(final_ckpt)

    if best_state_path.exists():
        model.load_state_dict(torch.load(best_state_path, map_location=device, weights_only=True))
        best_state_path.unlink()

    export_path = export_ternary_checkpoint(model, cfg.export_dir, dtype=torch.float16)
    tokenizer.save_pretrained(export_path)

    hours_est = estimate_phase4_hours(
        tok_per_sec,
        {
            "warmup_0.5B_tokens": 500_000_000,
            "one_distill_run_tokens": cfg.phase4_target_tokens,
        },
    )
    summary = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": amp_dtype,
        "seq_len": cfg.max_seq_len,
        "batch_tokens_per_step": cfg.batch_size * cfg.grad_accum_steps,
        "final_loss": history[-1]["loss"],
        "min_loss": min(r["loss"] for r in history),
        "best_avg_loss": round(best_avg_loss, 6),
        "best_step": best_step,
        "tokens_per_sec": round(tok_per_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "phase4_target_tokens": cfg.phase4_target_tokens,
        "phase4_estimates": hours_est,
        "final_shadow_checkpoint": str(final_ckpt),
        "exported_ternary_hf": str(export_path),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "history": history}, indent=2),
        encoding="utf-8",
    )

    if wb_run is not None:
        wb_run.summary.update(summary)
        wb_run.finish()

    return summary
