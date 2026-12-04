"""End-to-end tests for Stage 1 stream-resumable warm-up and Stage 2 C/E/F distillation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from train.distill import DistillConfig, run_distill
from train.warmup import WarmupConfig, run_warmup


def _tiny_qwen3_dir(root: Path) -> Path:
    model_dir = root / "tiny_qwen3"
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
    return model_dir


def test_warmup_exact_stream_resume_and_run_card(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_dir = _tiny_qwen3_dir(tmp_path)

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    rng = np.random.default_rng(7)
    np.save(shard_dir / "shard_000.npy", rng.integers(3, 64, size=(6, 16), dtype=np.uint32))
    np.save(shard_dir / "shard_001.npy", rng.integers(3, 64, size=(6, 16), dtype=np.uint32))

    # 1. Uninterrupted 4-step run (target_tokens = 4 * 2 * 1 * 16 = 128)
    full_cfg = WarmupConfig(
        run_name="warmup-full",
        model_name_or_path=str(model_dir),
        shard_dir=str(shard_dir),
        val_sequences=2,
        target_tokens=128,
        batch_size=2,
        grad_accum_steps=1,
        pos_chunk_size=8,
        amp_dtype="fp32",
        grad_checkpointing=False,
        eval_fp16_baseline=True,
        eval_every_tokens=64,
        save_every_minutes=999.0,
        save_every_steps=2,
        log_every_steps=1,
        wandb_mode="disabled",
        hourly_rate_usd=0.0,
        output_dir="ckpt_full",
    )
    full_res = run_warmup(full_cfg)
    assert full_res["cost_usd"] == 0.0
    assert full_res["metrics"]["fp16_base_val_ppl"] is not None
    assert (tmp_path / "results/run_cards/warmup-full.json").exists()
    assert len((tmp_path / "ckpt_full/metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 4

    # 2. Interrupted at 2 steps (64 tokens) and resumed to 4 steps (128 tokens)
    part_cfg = WarmupConfig(
        run_name="warmup-resumed",
        model_name_or_path=str(model_dir),
        shard_dir=str(shard_dir),
        val_sequences=2,
        target_tokens=64,
        batch_size=2,
        grad_accum_steps=1,
        pos_chunk_size=8,
        amp_dtype="fp32",
        grad_checkpointing=False,
        eval_fp16_baseline=True,
        eval_every_tokens=64,
        save_every_minutes=999.0,
        save_every_steps=2,
        log_every_steps=1,
        wandb_mode="disabled",
        output_dir="ckpt_resume",
    )
    run_warmup(part_cfg)
    ckpt = torch.load(tmp_path / "ckpt_resume/checkpoint_latest.pt", weights_only=False)
    assert ckpt["step"] == 2
    assert ckpt["stream_state"] == {"shard_idx": 0, "row_offset": 4, "epoch": 0}

    part_cfg.target_tokens = 128
    resumed_res = run_warmup(part_cfg)
    assert abs(resumed_res["metrics"]["final_train_loss"] - full_res["metrics"]["final_train_loss"]) < 1e-6
    assert abs(resumed_res["metrics"]["best_val_ppl"] - full_res["metrics"]["best_val_ppl"]) < 1e-5
    assert len((tmp_path / "ckpt_resume/metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_distill_variants_c_e_f_and_checkpoint_export(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_dir = _tiny_qwen3_dir(tmp_path)

    # First produce a tiny Stage 1 warmed-up checkpoint
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    rng = np.random.default_rng(11)
    np.save(shard_dir / "shard_000.npy", rng.integers(3, 64, size=(6, 16), dtype=np.uint32))
    w_res = run_warmup(
        WarmupConfig(
            run_name="w-init",
            model_name_or_path=str(model_dir),
            shard_dir=str(shard_dir),
            val_sequences=2,
            target_tokens=64,
            batch_size=2,
            grad_accum_steps=1,
            amp_dtype="fp32",
            grad_checkpointing=False,
            eval_fp16_baseline=False,
            save_every_minutes=999.0,
            save_every_steps=2,
            wandb_mode="disabled",
            output_dir="ckpt_w",
        )
    )

    # Build tiny distillation train + dev dataset & teacher cache
    train_jsonl = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    split_path = tmp_path / "split.json"
    cache_dir.mkdir()

    rows = []
    offsets = [0]
    all_ids, all_lps = [], []
    for i in range(6):
        is_irrel = i in (2, 5)
        p_ids = [3, 4, 5, 6]
        t_ids = [7, 8, 2] if is_irrel else [9, 10, 11, 2]
        t_w = [1.0] * len(t_ids) if is_irrel else [1.0, 2.0, 2.0, 1.0]
        rows.append(
            {
                "id": f"ex_{i}",
                "source": "xlam_irrelevance" if is_irrel else "xlam_60k",
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
                "tool_calls": [] if is_irrel else [{"name": "f", "arguments": {}}],
                "prompt_text": "p",
                "target_text": "no" if is_irrel else '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>',
                "prompt_ids": p_ids,
                "target_ids": t_ids,
                "target_weights": t_w,
            }
        )
        t_len = len(t_ids)
        row_ids = np.stack([rng.permutation(64)[:32] for _ in range(t_len)]).astype(np.int32)
        full = rng.normal(0, 1.5, size=(t_len, 64))
        full = full - np.log(np.exp(full).sum(-1, keepdims=True))
        all_ids.append(row_ids)
        all_lps.append(np.take_along_axis(full, row_ids, axis=1).astype(np.float16))
        offsets.append(offsets[-1] + t_len)

    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.save(cache_dir / "offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(cache_dir / "topk_ids.npy", np.concatenate(all_ids, axis=0))
    np.save(cache_dir / "topk_logprobs.npy", np.concatenate(all_lps, axis=0))
    split_path.write_text(
        json.dumps({"train_indices": [0, 1, 2, 3], "dev_indices": [4, 5], "dropped_indices": []}),
        encoding="utf-8",
    )

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return 9 if tok_str == "<tool_call>" else 10
        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "no"

    for variant, init_ckpt, kl_w, expected_lr in [
        ("C", None, 0.5, 2e-5),
        ("E", w_res["best_checkpoint_dir"], 0.5, 2e-4),
        ("F", w_res["best_checkpoint_dir"], 0.5, 2e-4),
    ]:
        res = run_distill(
            DistillConfig(
                run_name=f"run-{variant}",
                variant=variant,
                model_name_or_path=str(model_dir),
                init_checkpoint=init_ckpt,
                train_jsonl=str(train_jsonl),
                cache_dir=str(cache_dir),
                split_path=str(split_path),
                max_seq_len=64,
                max_steps=2,
                batch_size=2,
                grad_accum_steps=1,
                lr=None,
                kl_weight=kl_w,
                amp_dtype="fp32",
                grad_checkpointing=False,
                eval_every_steps=2,
                eval_grammar=True,
                dev_batch_size=2,
                dev_gen_batch_size=2,
                dev_max_new_tokens=4,
                wandb_mode="disabled",
                output_dir=f"out-{variant}",
            ),
            tokenizer=DummyTok(),
        )
        assert res["lr"] == expected_lr
        assert (tmp_path / f"results/run_cards/run-{variant}.json").exists()
        assert len((tmp_path / f"out-{variant}/metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
        assert (tmp_path / f"out-{variant}/best_hf/config.json").exists()
        if variant == "C":
            assert res["kl_weight"] == 0.5
            assert res["best_snapped_dir"] is None
        elif variant == "E":
            assert res["kl_weight"] == 0.0
            assert (tmp_path / "out-E/best_snapped/config.json").exists()
        else:
            assert res["kl_weight"] == 0.5
            assert (tmp_path / "out-F/best_snapped/config.json").exists()


def test_distill_atomic_checkpoint_and_resume(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_dir = _tiny_qwen3_dir(tmp_path)

    train_jsonl = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    split_path = tmp_path / "split.json"
    cache_dir.mkdir()

    rng = np.random.default_rng(29)
    rows = []
    offsets = [0]
    all_ids, all_lps = [], []
    for i in range(6):
        p_ids = [3, 4, 5, 6]
        t_ids = [9, 10, 11, 2]
        rows.append(
            {
                "id": f"ex_{i}",
                "source": "xlam_60k",
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
                "tool_calls": [{"name": "f", "arguments": {}}],
                "prompt_text": "p",
                "target_text": '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>',
                "prompt_ids": p_ids,
                "target_ids": t_ids,
                "target_weights": [1.0, 2.0, 2.0, 1.0],
            }
        )
        t_len = len(t_ids)
        row_ids = np.stack([rng.permutation(64)[:32] for _ in range(t_len)]).astype(np.int32)
        full = rng.normal(0, 1.5, size=(t_len, 64))
        full = full - np.log(np.exp(full).sum(-1, keepdims=True))
        all_ids.append(row_ids)
        all_lps.append(np.take_along_axis(full, row_ids, axis=1).astype(np.float16))
        offsets.append(offsets[-1] + t_len)

    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.save(cache_dir / "offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(cache_dir / "topk_ids.npy", np.concatenate(all_ids, axis=0))
    np.save(cache_dir / "topk_logprobs.npy", np.concatenate(all_lps, axis=0))
    split_path.write_text(
        json.dumps({"train_indices": [0, 1, 2, 3], "dev_indices": [4, 5], "dropped_indices": []}),
        encoding="utf-8",
    )

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return 9 if tok_str == "<tool_call>" else 10
        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "no"

    def _cfg(out_dir: str, max_steps: int) -> DistillConfig:
        return DistillConfig(
            run_name=out_dir,
            variant="F",
            model_name_or_path=str(model_dir),
            train_jsonl=str(train_jsonl),
            cache_dir=str(cache_dir),
            split_path=str(split_path),
            max_seq_len=64,
            max_steps=max_steps,
            batch_size=2,
            grad_accum_steps=1,
            lr=1e-4,
            amp_dtype="fp32",
            grad_checkpointing=False,
            eval_every_steps=2,
            dev_batch_size=2,
            dev_gen_batch_size=2,
            dev_max_new_tokens=4,
            save_every_minutes=999.0,
            save_every_steps=2,
            resume=True,
            wandb_mode="disabled",
            output_dir=out_dir,
        )

    run_distill(_cfg("uninterrupted", max_steps=4), tokenizer=DummyTok())
    run_distill(_cfg("resumed", max_steps=2), tokenizer=DummyTok())
    assert (tmp_path / "resumed" / "checkpoint_latest.pt").exists()
    run_distill(_cfg("resumed", max_steps=4), tokenizer=DummyTok())

    h_full = json.loads((tmp_path / "uninterrupted" / "history.json").read_text(encoding="utf-8"))
    h_res = json.loads((tmp_path / "resumed" / "history.json").read_text(encoding="utf-8"))
    assert len(h_full) == len(h_res) == 4
    for r1, r2 in zip(h_full, h_res):
        assert r1["step"] == r2["step"]
        assert r1["epoch"] == r2["epoch"]
        assert abs(r1["loss_total"] - r2["loss_total"]) < 1e-5
