import copy

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from model import (
    BitLinear,
    SubLN,
    absmax_quantize_activations,
    absmean_quantize_weights,
    export_ternary_checkpoint,
    load_ternary,
    patch_qwen3,
    set_quantize,
)


def tiny_cfg(layers=2):
    # 8 heads x 32 = 256 != hidden 128, like the real 16 x 128 = 2048 != 1024
    return Qwen3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        tie_word_embeddings=True,
    )


@pytest.fixture
def model():
    torch.manual_seed(0)
    return patch_qwen3(Qwen3ForCausalLM(tiny_cfg()))


# --- BitLinear --------------------------------------------------------------
def test_weights_are_ternary():
    w = torch.randn(64, 32)
    w_q, gamma = absmean_quantize_weights(w)
    assert set(torch.unique(w_q / gamma).round().tolist()) <= {-1.0, 0.0, 1.0}
    assert torch.allclose(w_q.abs().unique()[w_q.abs().unique() > 0], gamma)


def test_activations_in_int8_range():
    x = torch.randn(4, 10, 32) * 7
    x_q = absmax_quantize_activations(x)
    scale = x.abs().amax(-1, keepdim=True) / 127
    ints = x_q / scale
    assert torch.allclose(ints, ints.round(), atol=1e-3)
    ints = ints.round()
    assert ints.min().item() >= -128 and ints.max().item() <= 127


def test_gradient_reaches_shadow_weight():
    layer = BitLinear(32, 16)
    layer(torch.randn(3, 32)).sum().backward()
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0


def test_equals_nn_linear_when_quantize_off():
    lin = nn.Linear(32, 16)
    bl = BitLinear.from_linear(lin)
    bl.quantize = False
    x = torch.randn(5, 32)
    assert torch.allclose(bl(x), lin(x), atol=1e-6)


# --- SubLN and patching -----------------------------------------------------
def test_subln_starts_at_one(model):
    for m in model.modules():
        if isinstance(m, SubLN):
            assert torch.all(m.weight == 1.0)


def test_module_counts_real_depth():
    m = patch_qwen3(Qwen3ForCausalLM(tiny_cfg(layers=28)))
    assert sum(isinstance(x, BitLinear) for x in m.modules()) == 196
    assert sum(isinstance(x, SubLN) for x in m.modules()) == 56


def test_param_count_only_adds_subln():
    cfg = tiny_cfg()
    base = sum(p.numel() for p in Qwen3ForCausalLM(cfg).parameters())
    patched = sum(p.numel() for p in patch_qwen3(Qwen3ForCausalLM(cfg)).parameters())
    added = cfg.num_hidden_layers * (cfg.num_attention_heads * cfg.head_dim + cfg.intermediate_size)
    assert patched - base == added


def test_subln_widths(model):
    layer = model.model.layers[0]
    assert layer.self_attn.attn_sub_norm.weight.shape[0] == 8 * 32
    assert layer.mlp.ffn_sub_norm.weight.shape[0] == 384


def test_subln_is_actually_applied(model):
    x = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        a = model(x).logits
        model.model.layers[0].self_attn.attn_sub_norm.weight.mul_(3.0)
        b = model(x).logits
    assert not torch.allclose(a, b)


def test_embeddings_and_norms_untouched(model):
    assert type(model.model.embed_tokens) is nn.Embedding
    assert type(model.lm_head) is nn.Linear
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


def test_forward_and_backward_run(model):
    x = torch.randint(0, 512, (2, 16))
    loss = model(x, labels=x).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert model.model.layers[0].mlp.ffn_sub_norm.weight.grad is not None


def test_patch_twice_refuses(model):
    with pytest.raises(RuntimeError):
        patch_qwen3(model)


def test_deepcopy_uses_its_own_subln(model):
    c = copy.deepcopy(model)
    x = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        before = model(x).logits
        c.model.layers[0].self_attn.attn_sub_norm.weight.zero_()
        assert not torch.allclose(c(x).logits, before)
        assert torch.allclose(model(x).logits, before)


# --- export / reload --------------------------------------------------------
def test_export_reload_roundtrip(model, tmp_path):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, SubLN):
                m.weight.mul_(1.3)
    export_ternary_checkpoint(model, tmp_path, dtype=torch.float32)
    r = load_ternary(tmp_path)
    x = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        assert torch.allclose(r(x).logits, model.eval()(x).logits, atol=1e-4)
    w = r.model.layers[1].mlp.up_proj.weight
    assert len(torch.unique(w)) <= 3


def test_training_checkpoint_roundtrip(model, tmp_path):
    with torch.no_grad():
        model.model.layers[0].mlp.ffn_sub_norm.weight.mul_(0.7)
    model.save_pretrained(tmp_path)
    r = load_ternary(tmp_path)
    assert all(not m.weights_snapped for m in r.modules() if isinstance(m, BitLinear))
    x = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        assert torch.allclose(r(x).logits, model.eval()(x).logits, atol=1e-5)


def test_resnapping_is_not_a_noop():
    w_q, gamma = absmean_quantize_weights(torch.randn(64, 64))
    w_q2, gamma2 = absmean_quantize_weights(w_q)
    assert gamma2 < gamma and not torch.allclose(w_q, w_q2)
