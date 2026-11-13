import json
import pytest
from transformers import AutoTokenizer

from data.converters import convert_hermes, convert_xlam_60k, convert_xlam_irrelevance
from data.formatting import render_prompt_and_target
from data.span_marker import compute_target_token_weights, find_tool_call_value_spans


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("export/tiny-qwen3-ternary-hf", use_fast=True)


def test_golden_xlam_60k_parallel(tokenizer):
    raw = {
        "id": 7,
        "query": "Check weather in Chennai and Madurai in celsius.",
        "tools": json.dumps([
            {
                "name": "get_weather",
                "description": "Fetch current weather.",
                "parameters": {
                    "city": {"type": "str", "description": "City name"},
                    "unit": {"type": "str, optional", "default": "celsius"},
                },
            }
        ]),
        "answers": json.dumps([
            {"name": "get_weather", "arguments": {"city": "Chennai", "unit": "celsius"}},
            {"name": "get_weather", "arguments": {"city": "Madurai", "unit": "celsius"}},
        ]),
    }
    ex = convert_xlam_60k(raw, idx=0)
    prompt, target = render_prompt_and_target(ex, tokenizer)

    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert '"get_weather"' in prompt
    expected_target = (
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Chennai", "unit": "celsius"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Madurai", "unit": "celsius"}}\n</tool_call><|im_end|>'
    )
    assert target == expected_target


def test_golden_xlam_irrelevance(tokenizer):
    raw = {
        "query": "Book a flight to Delhi tomorrow.",
        "tools": json.dumps([
            {
                "name": "get_weather",
                "description": "Fetch current weather.",
                "parameters": {"city": {"type": "str"}},
            }
        ]),
        "answers": "[]",
    }
    ex = convert_xlam_irrelevance(raw, idx=0)
    prompt, target = render_prompt_and_target(ex, tokenizer)

    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<tool_call>" not in target
    assert target.endswith("<|im_end|>")


def test_golden_hermes_single_turn(tokenizer):
    tool_schema = {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert between currencies.",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "number"}, "to": {"type": "string"}},
                "required": ["amount", "to"],
            },
        },
    }
    raw = {
        "conversations": [
            {"from": "system", "value": f"You are helpful.\n<tools>\n{json.dumps(tool_schema)}\n</tools>"},
            {"from": "human", "value": "Convert 500 USD to INR."},
            {"from": "gpt", "value": '<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 500, "to": "INR"}}\n</tool_call>'},
        ]
    }
    ex = convert_hermes(raw, idx=0)
    prompt, target = render_prompt_and_target(ex, tokenizer)

    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    expected_target = (
        '<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 500, "to": "INR"}}\n</tool_call><|im_end|>'
    )
    assert target == expected_target


def test_span_marker_quotes_and_non_ascii(tokenizer):
    call = {
        "name": "send_note",
        "arguments": {
            "quote": 'He said "hello" in São Paulo & தமிழ்',
            "count": 42,
        },
    }
    target = f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call><|im_end|>"
    spans = find_tool_call_value_spans(target)
    extracted = [target[s:e] for s, e in spans]
    assert extracted == ["send_note", r'He said \"hello\" in São Paulo & தமிழ்', "42"]

    token_ids, weights = compute_target_token_weights(target, tokenizer)
    assert len(token_ids) == len(weights)
    marked_text = tokenizer.decode(
        [tid for tid, w in zip(token_ids, weights) if w == 2.0]
    )
    unmarked_text = tokenizer.decode(
        [tid for tid, w in zip(token_ids, weights) if w == 1.0]
    )

    # Function name and argument values (including escaped quotes and non-ASCII) are weighted 2.0
    assert "send_note" in marked_text
    assert "São Paulo" in marked_text
    assert "தமிழ்" in marked_text
    assert "42" in marked_text
    # Structural JSON keys & tags stay at weight 1.0
    assert "<tool_call>" in unmarked_text
    assert "</tool_call>" in unmarked_text
    assert "<|im_end|>" in unmarked_text
    assert "quote" in unmarked_text


def test_hermes_escaped_newline_and_python_quotes(tokenizer):
    tool_schema = {
        "type": "function",
        "function": {
            "name": "extract_queries",
            "description": "Extract search queries.",
            "parameters": {
                "type": "object",
                "properties": {"queries": {"type": "array"}},
                "required": ["queries"],
            },
        },
    }
    raw = {
        "id": "hermes_py_quote",
        "conversations": [
            {"from": "system", "value": f"<tools>\\n{json.dumps(tool_schema)}\\n</tools>"},
            {"from": "human", "value": "Extract queries from this passage."},
            {
                "from": "gpt",
                "value": '<tool_call>\\n{"name": "extract_queries", "arguments": {"queries": [\'How do you define "grading"?\']}}\\n</tool_call>',
            },
        ],
    }
    ex = convert_hermes(raw, idx=1100)
    _, target = render_prompt_and_target(ex, tokenizer)
    assert ex.tool_calls[0]["arguments"]["queries"] == ['How do you define "grading"?']
    assert target.endswith("</tool_call><|im_end|>")
