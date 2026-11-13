from __future__ import annotations
import json
import re
from transformers import PreTrainedTokenizerBase

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def _collect_value_spans(
    s: str,
    i: int,
    base_offset: int,
    decoder: json.JSONDecoder,
    out: list[tuple[int, int]],
) -> int:
    i = _skip_ws(s, i)
    if i >= len(s):
        return i
    ch = s[i]
    if ch == "{":
        i = _skip_ws(s, i + 1)
        if i < len(s) and s[i] == "}":
            return i + 1
        while i < len(s):
            i = _skip_ws(s, i)
            _, i = decoder.raw_decode(s, i)  # object key
            i = _skip_ws(s, i)
            if s[i] != ":":
                raise ValueError(f"Expected ':' at {i}")
            i = _collect_value_spans(s, i + 1, base_offset, decoder, out)
            i = _skip_ws(s, i)
            if s[i] == ",":
                i += 1
            elif s[i] == "}":
                return i + 1
            else:
                raise ValueError(f"Expected ',' or '}}' at {i}")
    elif ch == "[":
        i = _skip_ws(s, i + 1)
        if i < len(s) and s[i] == "]":
            return i + 1
        while i < len(s):
            i = _collect_value_spans(s, i, base_offset, decoder, out)
            i = _skip_ws(s, i)
            if s[i] == ",":
                i += 1
            elif s[i] == "]":
                return i + 1
            else:
                raise ValueError(f"Expected ',' or ']' at {i}")
    else:
        val, end = decoder.raw_decode(s, i)
        # For non-empty strings, mark inner characters so standalone quote tokens stay weight 1.0
        if isinstance(val, str) and end - i > 2:
            out.append((base_offset + i + 1, base_offset + end - 1))
        else:
            out.append((base_offset + i, base_offset + end))
        return end
    return i


def find_tool_call_value_spans(target_text: str) -> list[tuple[int, int]]:
    decoder = json.JSONDecoder()
    spans: list[tuple[int, int]] = []
    for match in _TOOL_CALL_RE.finditer(target_text):
        inner = match.group(1)
        ws_lead = len(inner) - len(inner.lstrip(" \t\r\n"))
        json_str = inner.strip()
        if not json_str.startswith("{"):
            continue
        base_offset = match.start(1) + ws_lead

        i = _skip_ws(json_str, 1)  # after '{'
        while i < len(json_str) and json_str[i] != "}":
            key, i = decoder.raw_decode(json_str, i)
            i = _skip_ws(json_str, i)
            if json_str[i] != ":":
                raise ValueError(f"Expected ':' after key {key!r}")
            val_start = _skip_ws(json_str, i + 1)
            if key in ("name", "arguments"):
                i = _collect_value_spans(json_str, val_start, base_offset, decoder, spans)
            else:
                _, i = decoder.raw_decode(json_str, val_start)
            i = _skip_ws(json_str, i)
            if i < len(json_str) and json_str[i] == ",":
                i = _skip_ws(json_str, i + 1)
    return spans


def compute_target_token_weights(
    target_text: str,
    tokenizer: PreTrainedTokenizerBase,
    span_weight: float = 2.0,
    base_weight: float = 1.0,
) -> tuple[list[int], list[float]]:
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Fast tokenizer is required for return_offsets_mapping=True")

    spans = find_tool_call_value_spans(target_text)
    enc = tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    weights: list[float] = []
    for t_start, t_end in offsets:
        is_marked = (
            t_end > t_start
            and any(t_start < s_end and t_end > s_start for s_start, s_end in spans)
        )
        weights.append(span_weight if is_marked else base_weight)
    return input_ids, weights
