from __future__ import annotations

from contextlib import contextmanager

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

        self.weights_snapped: bool = False

        self._frozen_weight: torch.Tensor | None = None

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

        with torch.no_grad():
            x_q_val = absmax_quantize_activations(x)
        x_q = x + (x_q_val - x).detach()

        if self._frozen_weight is not None:
            if torch.is_grad_enabled() and self.weight.requires_grad:
                raise RuntimeError("frozen_quant is active during a grad-enabled forward pass")
            w_eff = (
                self._frozen_weight
                if self._frozen_weight.dtype == x_q.dtype
                else self._frozen_weight.to(x_q.dtype)
            )
            return F.linear(x_q, w_eff, b)

        if self.weights_snapped:
            return F.linear(x_q, self.weight.to(x_q.dtype), b)

        with torch.no_grad():
            w_q_val, _ = absmean_quantize_weights(self.weight)
        w_q = self.weight + (w_q_val - self.weight).detach()
        return F.linear(x_q, w_q.to(x_q.dtype), b)


@contextmanager
def frozen_quant(model: nn.Module, dtype: torch.dtype | None = None):
    """Cache quantized ternary weights once across BitLinear modules for eval/generation.

    Does not mutate FP32 shadow weights or alter state_dict() keys. Always clears
    cached tensors on exit.
    """
    bit_layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    prev_frozen = [m._frozen_weight for m in bit_layers]
    try:
        with torch.no_grad():
            for m in bit_layers:
                if not m.quantize:
                    m._frozen_weight = None
                    continue
                if m.weights_snapped:
                    w_eff = m.weight.detach()
                else:
                    w_q_val, _ = absmean_quantize_weights(m.weight)
                    w_eff = (m.weight + (w_q_val - m.weight)).detach()
                m._frozen_weight = w_eff.to(dtype) if dtype is not None else w_eff
        yield model
    finally:
        for m, prev in zip(bit_layers, prev_frozen):
            m._frozen_weight = prev
