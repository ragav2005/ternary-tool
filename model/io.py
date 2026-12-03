from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import PreTrainedModel, Qwen3Config, Qwen3ForCausalLM

from .layers import BitLinear
from .quant import absmean_quantize_weights
from .surgery import patch_qwen3


def ternary_state_dict(model: nn.Module, dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
    """Build a CPU state dict with snapped {-gamma, 0, +gamma} weights without copying the model."""
    snapped = {}
    for name, m in model.named_modules():
        if isinstance(m, BitLinear):
            snapped[f"{name}.weight"] = absmean_quantize_weights(m.weight.detach())[0]
    if getattr(model.config, "ternary_subln", False):
        assert snapped, "Expected BitLinear modules in ternary+SubLN model, found none."
    out = {k: snapped.get(k, v.detach()).to("cpu", dtype) for k, v in model.state_dict().items()}
    if getattr(model.config, "ternary_subln", False):
        subln_keys = [k for k in out if "sub_norm" in k]
        assert subln_keys, "Missing SubLN tensors in snapped state dict."
    return out


def export_ternary_checkpoint(
    model: PreTrainedModel,
    out_dir: str | Path,
    dtype: torch.dtype = torch.float16,
    tokenizer: Any | None = None,
) -> Path:
    """Save snapped weights (and optional tokenizer files) for GGUF conversion.

    To save/resume training with FP32 shadow weights, use model.save_pretrained(dir)
    and reload via load_ternary(dir).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.config.ternary_snapped = True
    try:
        model.save_pretrained(out, state_dict=ternary_state_dict(model, dtype), safe_serialization=True)
    finally:
        model.config.ternary_snapped = False
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)
    return out


def load_ternary(
    path: str | Path,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> Qwen3ForCausalLM:
    """Reload a ternary + SubLN checkpoint (either training shadow weights or snapped export)."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = Qwen3Config.from_pretrained(path)
    assert getattr(cfg, "ternary_subln", False), "not a ternary+SubLN checkpoint"
    snapped = getattr(cfg, "ternary_snapped", False)
    cfg.ternary_subln = False
    cfg.ternary_snapped = False

    model = patch_qwen3(Qwen3ForCausalLM(cfg))
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.weights_snapped = snapped

    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state.update(load_file(f))
    if "lm_head.weight" not in state and cfg.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]

    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    return model.to(device=device, dtype=dtype).eval()
