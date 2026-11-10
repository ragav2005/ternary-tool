"""Configuration and CLI parsing for ternary Qwen3 QAT."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    data_path: str | None = None
    num_examples: int = 100
    max_seq_len: int = 384
    max_steps: int = 250
    batch_size: int = 4
    grad_accum_steps: int = 2
    lr: float = 3e-4
    subln_lr_mult: float = 2.0
    weight_decay: float = 0.01
    warmup_steps: int = 15
    max_grad_norm: float = 1.0
    amp_dtype: str = "bf16"  # "bf16", "fp16", or "fp32"
    grad_checkpointing: bool = True
    log_every: int = 10
    save_every: int = 100
    seed: int = 42
    output_dir: str = "checkpoints/week5-overfit"
    export_dir: str = "export/week5-overfit-ternary-hf"
    wandb_project: str = "ternary-tool"
    wandb_run_name: str = "week5-100ex-overfit"
    wandb_mode: str = "offline"  # "online", "offline", or "disabled"
    phase4_target_tokens: int = 30_000_000  # ~10k examples x ~1k tokens x 3 epochs

    def to_dict(self) -> dict:
        return asdict(self)


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Overfit 100 tool-call examples on ternary Qwen3-0.6B")
    p.add_argument("--model", dest="model_name_or_path", default=TrainConfig.model_name_or_path)
    p.add_argument("--data-path", default=TrainConfig.data_path)
    p.add_argument("--num-examples", type=int, default=TrainConfig.num_examples)
    p.add_argument("--max-seq-len", type=int, default=TrainConfig.max_seq_len)
    p.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--grad-accum-steps", type=int, default=TrainConfig.grad_accum_steps)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--subln-lr-mult", type=float, default=TrainConfig.subln_lr_mult)
    p.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    p.add_argument("--warmup-steps", type=int, default=TrainConfig.warmup_steps)
    p.add_argument("--max-grad-norm", type=float, default=TrainConfig.max_grad_norm)
    p.add_argument("--amp-dtype", choices=["bf16", "fp16", "fp32"], default=TrainConfig.amp_dtype)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    p.add_argument("--save-every", type=int, default=TrainConfig.save_every)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--output-dir", default=TrainConfig.output_dir)
    p.add_argument("--export-dir", default=TrainConfig.export_dir)
    p.add_argument("--wandb-project", default=TrainConfig.wandb_project)
    p.add_argument("--wandb-run-name", default=TrainConfig.wandb_run_name)
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=TrainConfig.wandb_mode)
    p.add_argument("--phase4-target-tokens", type=int, default=TrainConfig.phase4_target_tokens)
    args = p.parse_args(argv)
    return TrainConfig(**vars(args))
