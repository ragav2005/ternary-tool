"""
Writes:
  export/tiny-qwen3-ternary-hf/     HF checkpoint (fp16) incl. 4 SubLN tensors
  export/pytorch_ref_logits.pt      next-token logits for 10 prompts, computed
                                    from exactly the fp16 weights that were saved
"""

from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

OUT_DIR = Path("export/tiny-qwen3-ternary-hf")
REF_PATH = Path("export/pytorch_ref_logits.pt")


def absmean_ternary_snap(weight: torch.Tensor) -> torch.Tensor:

    gamma = weight.abs().mean().clamp(min=1e-8)
    return (torch.clamp(torch.round(weight / gamma), -1.0, 1.0) * gamma).to(weight.dtype)


def tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=151936,          # same as the real model
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        initializer_range=0.1,      # default 0.02 gives near-flat logits; argmax parity becomes noise
    )


def add_subln(model: Qwen3ForCausalLM, gen: torch.Generator | None = None) -> None:

    eps = model.config.rms_norm_eps
    for layer in model.model.layers:
        for parent, proj, name in (
            (layer.self_attn, layer.self_attn.o_proj, "attn_sub_norm"),
            (layer.mlp, layer.mlp.down_proj, "ffn_sub_norm"),
        ):
            norm = Qwen3RMSNorm(proj.in_features, eps=eps).to(proj.weight.dtype)
            if gen is not None:
                with torch.no_grad():
                    norm.weight.copy_(1.0 + 0.15 * torch.randn(proj.in_features, generator=gen))
            parent.add_module(name, norm)
            orig = proj.forward
            proj.forward = lambda x, _n=norm, _f=orig: _f(_n(x))


def snap_block_weights(model: Qwen3ForCausalLM) -> None:
    for i, layer in enumerate(model.model.layers):
        a, m = layer.self_attn, layer.mlp
        for proj in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj):
            with torch.no_grad():
                proj.weight.copy_(absmean_ternary_snap(proj.weight))
            vals = torch.unique(proj.weight)
            assert len(vals) <= 3 and len(torch.unique(vals.abs())) <= 2, f"layer {i}: {vals}"


def load_tiny(path: Path = OUT_DIR, dtype=torch.float32) -> Qwen3ForCausalLM:

    model = Qwen3ForCausalLM(Qwen3Config.from_pretrained(path)).to(dtype)
    add_subln(model)
    from safetensors.torch import load_file
    state = load_file(path / "model.safetensors")
    if "lm_head.weight" not in state:                       # tied: saved once
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=True)
    return model.eval()


PROMPTS = [
    "Hello world",
    "Calculate the area of a circle with radius 5.",
    "<|im_start|>user\nWhat is the weather in Chennai?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "def fibonacci(n):",
    '{"name": "get_weather", "arguments": {"city": "Madurai"}}',
    "1 + 1 = 2, 2 + 2 = 4, 3 + 3 =",
    "Translate to Tamil: Good morning",
    "SELECT * FROM users WHERE age > 25;",
    "The quick brown fox jumps over the lazy dog.",
    "<tool_call>\n",
]


def main() -> None:
    torch.manual_seed(42)
    tok_dir = "../Qwen3-0.6B" if Path("../Qwen3-0.6B").exists() else "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)

    model = Qwen3ForCausalLM(tiny_config()).float()
    add_subln(model, gen=torch.Generator().manual_seed(42))
    snap_block_weights(model)

    # Save fp16
    # weights llama.cpp will see, not from the fp32 originals.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(OUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUT_DIR)
    ref_model = load_tiny(OUT_DIR, torch.float32)

    subln = [k for k in ref_model.state_dict() if "sub_norm" in k]
    assert len(subln) == 4, subln
    print("SubLN tensors:", subln)

    records = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tokenizer.encode(p, add_special_tokens=False)
            logits = ref_model(torch.tensor([ids])).logits[0, -1].float()
            top2 = logits.topk(2).values
            records.append({"prompt": p, "token_ids": ids, "next_token_logits": logits})
            print(f"{len(ids):3d} tokens  top1-top2 gap {float(top2[0] - top2[1]):.3f}  {p[:40]!r}")
    REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, REF_PATH)
    print(f"Saved {OUT_DIR} and {len(records)} reference logit vectors to {REF_PATH}")


if __name__ == "__main__":
    main()
