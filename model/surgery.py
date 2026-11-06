"""In-place model surgery to convert Qwen3 into ternary BitLinear + SubLN."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from .layers import BitLinear, SubLN

PROJ_NAMES = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)


def _subln_pre_hook(module: nn.Module, args):
    # Looks up the norm on the module at call time (no closure), so deepcopy,
    # .to(device), and reloads always reference the right SubLN instance.
    return (module._subln(args[0]),)


def _attach_subln(parent: nn.Module, proj: nn.Linear, name: str, eps: float) -> None:
    norm = SubLN(proj.in_features, eps=eps).to(device=proj.weight.device, dtype=torch.float32)
    parent.add_module(name, norm)            # state-dict key: ...self_attn.attn_sub_norm.weight
    object.__setattr__(proj, "_subln", norm) # plain reference, not a duplicate submodule
    proj.register_forward_pre_hook(_subln_pre_hook)


def set_quantize(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.quantize = enabled


def patch_qwen3(model: PreTrainedModel) -> PreTrainedModel:
    """Swap the 7 projections per block for BitLinear and insert 2 SubLNs in-place."""
    if getattr(model.config, "ternary_subln", False):
        raise RuntimeError("model is already patched; patching again would reset SubLN to 1.0")

    eps = model.config.rms_norm_eps
    for layer in model.model.layers:
        for sub, attr in PROJ_NAMES:
            parent = getattr(layer, sub)
            lin = getattr(parent, attr)
            assert type(lin) is nn.Linear, (
                f"expected plain nn.Linear at {sub}.{attr}, got {type(lin).__name__}"
            )
            setattr(parent, attr, BitLinear.from_linear(lin))

        _attach_subln(layer.self_attn, layer.self_attn.o_proj, "attn_sub_norm", eps)
        _attach_subln(layer.mlp, layer.mlp.down_proj, "ffn_sub_norm", eps)

    model.config.ternary_subln = True
    return model
