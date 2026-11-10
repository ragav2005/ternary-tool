"""Fast smoke test for QAT training loop, gradient checkpointing, and export."""
import json

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from model import load_ternary, patch_qwen3
from train import ToolOverfitDataset, TrainConfig, build_synthetic_tool_examples, train_overfit


def test_overfit_loop_decreases_loss_and_exports(tmp_path):
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained("export/tiny-qwen3-ternary-hf")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    model = patch_qwen3(Qwen3ForCausalLM(cfg).float())

    records = build_synthetic_tool_examples(num_examples=4, seed=42)
    dataset = ToolOverfitDataset(records, tokenizer, max_seq_len=384)

    train_cfg = TrainConfig(
        num_examples=4,
        max_seq_len=384,
        max_steps=30,
        batch_size=2,
        grad_accum_steps=1,
        lr=2e-3,
        warmup_steps=1,
        amp_dtype="fp32",
        grad_checkpointing=True,
        log_every=4,
        save_every=10,
        output_dir=str(tmp_path / "ckpt"),
        export_dir=str(tmp_path / "export"),
        wandb_mode="disabled",
    )

    summary = train_overfit(model, tokenizer, dataset, train_cfg)
    m = json.loads((tmp_path / "ckpt" / "metrics.json").read_text())["history"]
    assert summary["final_loss"] < 0.5 * m[0]["loss"], "loss did not halve in 30 steps"
    assert any("grad_norm/q_proj" in r for r in m), "per-layer gradient diagnostics missing"
    assert (tmp_path / "ckpt" / "checkpoint-10").exists()
    assert (tmp_path / "ckpt" / "final-shadow").exists()

    reloaded = load_ternary(tmp_path / "export")
    x = dataset[0]["input_ids"].unsqueeze(0)
    with torch.no_grad():
        logits = reloaded(x).logits
    assert torch.isfinite(logits).all()


def test_synthetic_examples_are_unique_and_cover_enums():
    recs = build_synthetic_tool_examples(100)
    calls = {json.dumps(r["target_call"], sort_keys=True) for r in recs}
    assert len(calls) == 100
    units = {r["target_call"]["arguments"].get("unit") for r in recs}
    assert {"celsius", "fahrenheit"} <= units
