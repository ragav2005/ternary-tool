from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from train.dev_eval import (
    ToolSchemaLogitsProcessor,
    evaluate_dev,
    evaluate_shard_ppl,
    extract_parsed_tool_calls,
    score_prediction,
)
from train.distill_data import DistillDataset


def test_extract_and_score_tool_calls():
    # Single tool call exact match (with reordered keys, int/float equivalence, and <|im_end|>)
    out = '<tool_call>\n{"arguments": {"unit": "c", "city": "Chennai", "n": 1.0}, "name": "get_weather"}\n</tool_call><|im_end|>'
    gold = [{"name": "get_weather", "arguments": {"city": "Chennai", "unit": "c", "n": 1}}]
    res = score_prediction(out, gold, is_irrelevance=False)
    assert res["exact"] is True and res["malformed"] is False

    # Parallel calls order-invariant exact match
    p_out = (
        '<tool_call>\n{"name": "f", "arguments": {"x": 2}}\n</tool_call>\n'
        '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>'
    )
    p_gold = [{"name": "f", "arguments": {"x": 1}}, {"name": "f", "arguments": {"x": 2}}]
    assert score_prediction(p_out, p_gold, is_irrelevance=False)["exact"] is True

    # Irrelevance refusal passes iff zero <tool_call> tags
    assert score_prediction("None of the tools fit.<|im_end|>", [], is_irrelevance=True)["exact"] is True
    assert score_prediction('<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>', [], is_irrelevance=True)["exact"] is False

    # Malformed JSON flagged
    calls, bad = extract_parsed_tool_calls('<tool_call>\n{"name": "f", bad}\n</tool_call>')
    assert calls is None and bad is True


def test_evaluate_shard_ppl_and_evaluate_dev_tiny_model(tmp_path: Path):
    import json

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
    model = Qwen3ForCausalLM(cfg)
    seqs = np.random.default_rng(0).integers(3, 64, size=(4, 20), dtype=np.int64)
    ppl = evaluate_shard_ppl(model, seqs, device=torch.device("cpu"), batch_size=2, amp_dtype="fp32", pos_chunk_size=8)
    assert 10.0 < ppl < 200.0

    # Minimal synthetic dev dataset + cache to exercise evaluate_dev end-to-end
    train_jsonl = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    split_path = tmp_path / "split.json"
    cache_dir.mkdir()

    rows = [
        {
            "id": "dev_0",
            "source": "xlam_60k",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}],
            "tool_calls": [{"name": "f", "arguments": {"x": 1}}],
            "prompt_text": "p",
            "target_text": "t",
            "prompt_ids": [3, 4, 5],
            "target_ids": [6, 7, 2],
            "target_weights": [1.0, 2.0, 1.0],
        },
        {
            "id": "dev_1",
            "source": "xlam_irrelevance",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
            "tool_calls": [],
            "prompt_text": "p",
            "target_text": "no",
            "prompt_ids": [3, 4],
            "target_ids": [8, 2],
            "target_weights": [1.0, 1.0],
        },
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.save(cache_dir / "offsets.npy", np.array([0, 3, 5], dtype=np.int64))
    np.save(cache_dir / "topk_ids.npy", np.zeros((5, 32), dtype=np.int32))
    np.save(cache_dir / "topk_logprobs.npy", np.full((5, 32), -4.0, dtype=np.float16))
    split_path.write_text(json.dumps({"train_indices": [], "dev_indices": [0, 1], "dropped_indices": []}), encoding="utf-8")

    dev_ds = DistillDataset(train_jsonl, cache_dir, split_path, split="dev", max_seq_len=64)

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return 6 if tok_str == "<tool_call>" else 7
        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "no"

    metrics = evaluate_dev(
        model=model,
        tokenizer=DummyTok(),
        dev_ds=dev_ds,
        device=torch.device("cpu"),
        amp_dtype="fp32",
        batch_size=1,
        gen_batch_size=2,
        max_new_tokens=4,
        eval_grammar=True,
    )
    assert "dev_ce" in metrics and metrics["dev_ce"] > 0.0
    assert "dev_ast_acc" in metrics
    assert "dev_first_tok_notool_acc" in metrics
    assert "dev_false_refusal_rate" in metrics
    assert "dev_ast_acc_grammar" in metrics
    assert "dev_grammar_fallbacks" in metrics


@pytest.mark.skipif(
    not Path("data/processed/week7_teacher_cache/topk_ids.npy").exists()
    or not Path("data/splits/week6_v1_split.json").exists(),
    reason="Real week7 cache or split file not present on disk",
)
def test_real_dev_gold_scorer_and_grammar_acceptance():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, use_fast=True)
    dev_ds = DistillDataset(split="dev", max_seq_len=1344)
    assert len(dev_ds) == 493

    for it in dev_ds.examples:
        # 1. Gold target_text must score 100% exact match
        res = score_prediction(it["target_text"], it["tool_calls"], it["is_irrelevance"])
        assert res["exact"], f"Scorer rejected gold row {it['id']}: {it['target_text'][:200]!r}"

        # 2. Grammar processor must accept every token of the gold target_ids
        proc = ToolSchemaLogitsProcessor(
            tokenizer=tok,
            batch_tools=[it["tools"]],
            prompt_len=0,
            eos_token_id=tok.eos_token_id,
        )
        specs = proc.batch_specs[0]
        for j, tid in enumerate(it["target_ids"]):
            so_far = tok.decode(it["target_ids"][:j], skip_special_tokens=False)
            assert proc._allow_candidate(tid, so_far, specs), (
                f"Grammar rejected gold token on {it['id']} at step {j}: {tok.decode([tid])!r}"
            )
