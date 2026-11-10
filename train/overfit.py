"""CLI entry point for 100-example overfit and greedy reproduction check."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from model import load_ternary, patch_qwen3
from .config import parse_args
from .data import ToolOverfitDataset, load_tool_records
from .engine import train_overfit


@torch.no_grad()
def verify_greedy_reproduction(export_dir: str, dataset: ToolOverfitDataset, gguf_check_dir: str | None = None) -> int:
    """Reload the snapped export and greedy-decode EVERY training prompt."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_ternary(export_dir, dtype=torch.float32, device=device)
    exact, prompts, targets = 0, [], []
    for i in range(len(dataset)):
        item = dataset[i]
        n_prompt = int((item["labels"] == -100).sum())
        prompt = item["input_ids"][:n_prompt]
        target = item["input_ids"][n_prompt:].tolist()
        ids = prompt.unsqueeze(0).to(device)
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=len(target) + 8,
            eos_token_id=target[-1],
            pad_token_id=target[-1],
        )
        got = out[0, n_prompt:].tolist()
        exact += got == target
        if got != target and i < 5:
            print(f"[mismatch {item['id']}] first diff at token {next(j for j, (a, b) in enumerate(zip(got + [-1] * 99, target)) if a != b)}")
        prompts.append(prompt.tolist())
        targets.append(target)
    if gguf_check_dir:
        Path(gguf_check_dir).mkdir(parents=True, exist_ok=True)
        Path(gguf_check_dir, "prompts.txt").write_text("\n".join(" ".join(map(str, p)) for p in prompts) + "\n")
        Path(gguf_check_dir, "targets.txt").write_text("\n".join(" ".join(map(str, t)) for t in targets) + "\n")
    return exact


def main() -> None:
    cfg = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = Qwen3ForCausalLM.from_pretrained(cfg.model_name_or_path, dtype=torch.float32)
    model = patch_qwen3(base_model)

    records = load_tool_records(cfg.data_path, num_examples=cfg.num_examples, seed=cfg.seed)
    dataset = ToolOverfitDataset(records, tokenizer, max_seq_len=cfg.max_seq_len)

    summary = train_overfit(model, tokenizer, dataset, cfg)
    print("\n=== Overfit Summary ===")
    print(json.dumps(summary, indent=2))

    print("\n=== Reloaded export: greedy reproduction of ALL training examples (PyTorch) ===")
    gguf_dir = str(Path(cfg.output_dir) / "gguf_check")
    exact = verify_greedy_reproduction(cfg.export_dir, dataset, gguf_check_dir=gguf_dir)
    print(f"Exact greedy matches: {exact}/{len(dataset)}")
    print(f"Next: convert {cfg.export_dir} to TQ2_0 and run greedy_gguf on {gguf_dir} (the gate).")


if __name__ == "__main__":
    main()
