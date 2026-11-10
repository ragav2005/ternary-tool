"""Tool-calling dataset construction and Qwen3 chat-template tokenization."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_trains",
            "description": "Search intercity trains between two stations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_inventory",
            "description": "Check stock quantity for a SKU in a warehouse.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string"},
                },
                "required": ["sku"],
            },
        },
    },
]

_CITIES = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Kolkata", "Kochi",
           "Coimbatore", "Jaipur", "Madurai", "Tiruchirappalli", "Lucknow", "Ahmedabad", "Mysuru"]
_STATIONS = [("MAS", "ED"), ("MAS", "AJJ"), ("SBC", "MAS"), ("CSMT", "PUNE"), ("NDLS", "JP"), ("MAS", "MDU"), ("CBE", "MAS")]
_DATES = ["2026-12-05", "2026-12-10", "2026-12-15", "2026-12-20", "2026-12-25"]
_CURRENCIES = [("USD", "INR", 120), ("EUR", "INR", 85), ("GBP", "INR", 250), ("JPY", "INR", 15000), ("INR", "USD", 5000)]
_SKUS = [("GPU-5070", "BLR-01"), ("SSD-990P", "MAA-02"), ("RAM-DDR5", "BOM-01"), ("CPU-7800X", "DEL-03"), ("PSU-850W", "HYD-01")]


def build_synthetic_tool_examples(num_examples: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic, UNIQUE tool-call records for the overfit test.

    Every record differs in its target call, so "overfits 100 examples" means 100
    distinct things memorised, not 60 plus repeats.
    """
    rng = random.Random(seed)
    makers = [
        lambda: ("Check the current weather in {city} using {unit}.",
                 {"name": "get_weather", "arguments": {"city": rng.choice(_CITIES),
                                                       "unit": rng.choice(["celsius", "fahrenheit"])}}),
        lambda: ("Find trains from {origin} to {destination} on {date}.",
                 {"name": "search_trains", "arguments": dict(zip(("origin", "destination"), rng.choice(_STATIONS)),
                                                            date=rng.choice(_DATES))}),
        lambda: ("Convert {amount} {from_currency} to {to_currency}.",
                 (lambda c: {"name": "convert_currency", "arguments": {
                     "amount": c[2] + 5 * rng.randint(0, 400), "from_currency": c[0], "to_currency": c[1]}})(rng.choice(_CURRENCIES))),
        lambda: ("How many units of {sku} are available in warehouse {warehouse}?",
                 {"name": "query_inventory", "arguments": {"sku": rng.choice(_SKUS)[0], "warehouse": rng.choice(_SKUS)[1]}}),
    ]
    tools = {t["function"]["name"]: t for t in TOOL_SCHEMAS}
    seen, records, attempts = set(), [], 0
    while len(records) < num_examples:
        attempts += 1
        if attempts > num_examples * 200:
            raise ValueError(f"only {len(records)} unique examples possible with these value lists")
        template, call = makers[len(records) % 4]()
        key = json.dumps(call, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        records.append({"id": f"ex_{len(records):03d}", "user_prompt": template.format(**call["arguments"]),
                        "tools": [tools[call["name"]]], "target_call": call})
    rng.shuffle(records)
    return records


def load_tool_records(data_path: str | None, num_examples: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Load records from JSONL if provided, otherwise build synthetic tool-call examples."""
    if data_path is None:
        return build_synthetic_tool_examples(num_examples=num_examples, seed=seed)

    path = Path(data_path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records[:num_examples]


def format_prompt_and_target(
    record: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[str, str]:
    """Render Qwen3 prompt (up to assistant turn) and exact target tool-call completion."""
    messages = [{"role": "user", "content": record["user_prompt"]}]
    tools = record.get("tools")

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        prompt_text = (f"<|im_start|>user\n{record['user_prompt']}<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    call_json = json.dumps(record["target_call"], ensure_ascii=False)
    if not prompt_text.endswith("</think>\n\n"):
        raise ValueError("prompt does not end with the empty think block; check enable_thinking / template")
    target_text = f"<tool_call>\n{call_json}\n</tool_call><|im_end|>"
    return prompt_text, target_text


class ToolOverfitDataset(Dataset):
    """Tokenized prompt + completion dataset with prompt tokens masked (-100)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_seq_len: int = 384,
    ):
        self.samples: list[dict[str, Any]] = []
        for rec in records:
            prompt_text, target_text = format_prompt_and_target(rec, tokenizer)
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)

            total_len = len(prompt_ids) + len(target_ids)
            if total_len > max_seq_len:
                raise ValueError(
                    f"Example {rec.get('id')} needs {total_len} tokens "
                    f"(prompt={len(prompt_ids)}, target={len(target_ids)}), "
                    f"exceeding max_seq_len={max_seq_len}. Increase --max-seq-len."
                )

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids

            self.samples.append(
                {
                    "id": rec.get("id", ""),
                    "prompt_text": prompt_text,
                    "target_text": target_text,
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_padded(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].size(0) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].size(0)
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = 1
        labels[i, :seq_len] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
