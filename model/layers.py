"""BitLinear and SubLN modules for ternary Qwen3."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from .quant import absmax_quantize_activations, absmean_quantize_weights


class SubLN(Qwen3RMSNorm):
    """RMSNorm (initialized to 1.0) placed immediately before o_proj and down_proj."""


class BitLinear(nn.Linear):
    """Ternary weights + 8-bit activations in forward; Straight-Through Estimator in backward."""

    def __init__(self, in_features, out_features, bias=False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.quantize: bool = True
        # True when self.weight already holds {-gamma, 0, +gamma} (a reloaded export).
        # Re-running absmean on snapped weights shrinks mean(|w|) by the non-zero fraction (~0.7).
        self.weights_snapped: bool = False

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> BitLinear:
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bias.to(x.dtype) if self.bias is not None else None
        if not self.quantize:
            return F.linear(x, self.weight.to(x.dtype), b)

        x_q = x + (absmax_quantize_activations(x) - x).detach()
        if self.weights_snapped:
            return F.linear(x_q, self.weight.to(x_q.dtype), b)

        w_q, _ = absmean_quantize_weights(self.weight)
        w_q = self.weight + (w_q - self.weight).detach()
        return F.linear(x_q, w_q.to(x_q.dtype), b)
