"""Pure quantization primitives for BitNet b1.58 (W1.58 A8)."""
from __future__ import annotations
import torch


def absmean_quantize_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weights to {-gamma, 0, +gamma} using one absmean scale per matrix."""
    w = weight.float()
    gamma = w.abs().mean().clamp(min=1e-5)
    w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
    return w_q.to(weight.dtype), gamma


def absmax_quantize_activations(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric 8-bit activation quantization: [-128, 127] * scale."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    x_q = torch.clamp(torch.round(xf / scale), -128.0, 127.0) * scale
    return x_q.to(x.dtype)
