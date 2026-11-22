from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from model import BitLinear, patch_qwen3
from model.layers import frozen_quant
from train.config import TrainConfig
from train.engine import bitlinear_diagnostics, build_optimizer
from train.loss import compute_distill_loss, compute_distill_loss_from_hidden


def _tiny_patched_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return patch_qwen3(Qwen3ForCausalLM(cfg)).to(dtype=torch.float32)


def test_bitlinear_nograd_ste_preserves_shadow_weight_gradients():
    torch.manual_seed(42)
    layer = BitLinear(16, 12, bias=False, dtype=torch.float32)
    x = torch.randn(2, 5, 16, requires_grad=True)
    y = layer(x)
    y.pow(2).mean().backward()

    assert x.grad is not None and x.grad.abs().sum().item() > 0.0
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum().item() > 0.0


def test_frozen_quant_exact_logits_and_state_dict():
    model = _tiny_patched_qwen3().eval()
    keys_before = list(model.state_dict().keys())
    shadow_before = {
        name: m.weight.detach().clone()
        for name, m in model.named_modules()
        if isinstance(m, BitLinear)
    }

    input_ids = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits
        with frozen_quant(model):
            assert list(model.state_dict().keys()) == keys_before
            fq_logits = model(input_ids=input_ids, use_cache=False).logits

    assert torch.allclose(fq_logits, ref_logits, atol=1e-6, rtol=0.0)
    assert list(model.state_dict().keys()) == keys_before
    for name, m in model.named_modules():
        if isinstance(m, BitLinear):
            assert m._frozen_weight is None
            assert torch.equal(m.weight.detach(), shadow_before[name])


def test_masked_lm_head_matches_full_logits_ce_and_kl():
    torch.manual_seed(7)
    B, T, H, V, K = 3, 12, 16, 64, 8
    lm_head_a = nn.Linear(H, V, bias=False)
    lm_head_b = nn.Linear(H, V, bias=False)
    lm_head_b.load_state_dict(lm_head_a.state_dict())

    h_a = torch.randn(B, T, H, requires_grad=True)
    h_b = h_a.detach().clone().requires_grad_(True)

    labels = torch.full((B, T), -100, dtype=torch.long)
    labels[:, 6:] = torch.randint(0, V, (B, T - 6))
    target_weights = torch.rand(B, T) + 0.5
    topk_ids = torch.argsort(torch.randn(B, T, V), dim=-1)[:, :, :K]
    topk_logprobs = torch.log_softmax(torch.randn(B, T, K), dim=-1) - 0.1
    is_irrel = torch.tensor([False, True, False])

    for tau in (1.0, 2.0):
        lm_head_a.zero_grad()
        lm_head_b.zero_grad()
        h_a.grad = None
        h_b.grad = None

        bd_full = compute_distill_loss(
            logits=lm_head_a(h_a),
            labels=labels,
            target_weights=target_weights,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
            is_irrelevance=is_irrel,
            ce_weight=1.0,
            kl_weight=0.5,
            temperature=tau,
        )
        bd_masked = compute_distill_loss_from_hidden(
            hidden=h_b,
            lm_head=lm_head_b,
            labels=labels,
            target_weights=target_weights,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
            is_irrelevance=is_irrel,
            ce_weight=1.0,
            kl_weight=0.5,
            temperature=tau,
        )

        assert bd_full.num_ce_tokens == bd_masked.num_ce_tokens
        assert bd_full.num_kl_tokens == bd_masked.num_kl_tokens
        assert torch.allclose(bd_full.total, bd_masked.total, atol=1e-5, rtol=1e-5)
        assert torch.allclose(bd_full.ce, bd_masked.ce, atol=1e-5, rtol=1e-5)
        assert torch.allclose(bd_full.kl, bd_masked.kl, atol=1e-5, rtol=1e-5)

        bd_full.total.backward()
        bd_masked.total.backward()
        assert torch.allclose(h_a.grad, h_b.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(lm_head_a.weight.grad, lm_head_b.weight.grad, atol=1e-5, rtol=1e-5)


def test_bitlinear_diagnostics_cpu_cache_matches_default():
    model = _tiny_patched_qwen3()
    input_ids = torch.randint(0, 128, (1, 8))
    prev_default: dict[str, torch.Tensor] = {}
    prev_cpu: dict[str, torch.Tensor] = {}

    for step in range(2):
        model.zero_grad()
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        d_def = bitlinear_diagnostics(model, prev_default, cpu_cache=False)
        d_cpu = bitlinear_diagnostics(model, prev_cpu, cpu_cache=True)
        assert set(d_def.keys()) == set(d_cpu.keys())
        for k in d_def:
            assert abs(d_def[k] - d_cpu[k]) < 1e-6
        for t in prev_cpu.values():
            assert t.device.type == "cpu" and t.dtype == torch.int8
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, BitLinear):
                    m.weight.add_(torch.randn_like(m.weight) * 0.05)


def test_build_optimizer_fused_flag_safe_on_cpu():
    model = _tiny_patched_qwen3()
    opt = build_optimizer(model, TrainConfig(lr=1.5e-4), fused=True)
    assert len(opt.param_groups) == 3
