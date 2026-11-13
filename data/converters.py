from __future__ import annotations
import ast
import json
import re
from typing import Any
from data.schema import ToolExample, normalize_tool

REFUSAL_TEMPLATES = (
    "None of the available tools can fulfill this request.",
    "I cannot complete this request because none of the provided tools support it.",
    "No matching tool is available for this task.",
    "The provided tools do not cover the information or action you requested.",
    "I do not have access to a tool that can handle this request.",
    "None of the available functions are suitable for answering this query.",
    "This request cannot be fulfilled with the currently available tools.",
    "I am unable to perform this action because no relevant tool is provided.",
    "There is no appropriate function available to answer this request.",
    "The available tool set does not include a function for this request.",
)

_TOOLS_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _parse_structured(val: Any) -> Any:
    """Parse strict JSON first; fall back to Python literal (for Hermes single-quoted dicts)."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    while s.startswith("\\n"):
        s = s[2:].strip()
    while s.endswith("\\n"):
        s = s[:-2].strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return ast.literal_eval(s)


def _parse_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    parsed = _parse_structured(raw_calls)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list of tool calls, got {type(parsed).__name__}")
    calls: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict) or "name" not in item:
            raise ValueError(f"Invalid tool call item: {item!r}")
        args = _parse_structured(item.get("arguments", {}))
        if not isinstance(args, dict):
            raise ValueError(f"Tool arguments must be dict, got {type(args).__name__}")
        calls.append({"name": str(item["name"]), "arguments": args})
    return calls


def convert_xlam_60k(raw: dict[str, Any], idx: int) -> ToolExample:
    query = str(raw["query"]).strip()
    tools = [normalize_tool(t) for t in _parse_structured(raw["tools"])]
    calls = _parse_tool_calls(raw["answers"])
    if not query or not tools or not calls:
        raise ValueError(f"Incomplete xLAM-60k record at idx={idx}")
    return ToolExample(
        id=f"xlam60k_{raw.get('id', idx)}",
        source="xlam_60k",
        query=query,
        tools=tools,
        tool_calls=calls,
    )


def convert_xlam_irrelevance(raw: dict[str, Any], idx: int) -> ToolExample:
    query = str(raw["query"]).strip()
    tools = [normalize_tool(t) for t in _parse_structured(raw["tools"])]
    raw_refusal = raw.get("response") or raw.get("refusal") or raw.get("answer") or ""
    if isinstance(raw_refusal, str):
        s = raw_refusal.strip()
        refusal = REFUSAL_TEMPLATES[idx % len(REFUSAL_TEMPLATES)] if (not s or s in ("[]", "{}")) else s
    else:
        refusal = REFUSAL_TEMPLATES[idx % len(REFUSAL_TEMPLATES)]
    if not query or not tools:
        raise ValueError(f"Incomplete xLAM-irrelevance record at idx={idx}")
    return ToolExample(
        id=f"xlamirrel_{raw.get('id', idx)}",
        source="xlam_irrelevance",
        query=query,
        tools=tools,
        tool_calls=[],
        refusal_text=refusal,
    )


def _extract_hermes_tools(raw: dict[str, Any], system_msg: str) -> list[dict[str, Any]]:
    # Prefer structured tools column if present and non-empty
    raw_col = raw.get("tools")
    if raw_col:
        parsed = _parse_structured(raw_col)
        if isinstance(parsed, list) and parsed:
            return [normalize_tool(t) for t in parsed]

    m = _TOOLS_RE.search(system_msg)
    if not m:
        raise ValueError("Missing <tools>...</tools> block in Hermes system prompt")
    body = m.group(1).strip()
    while body.startswith("\\n"):
        body = body[2:].strip()
    while body.endswith("\\n"):
        body = body[:-2].strip()
    if body.startswith("["):
        raw_tools = _parse_structured(body)
    else:
        raw_tools = [_parse_structured(line) for line in body.splitlines() if line.strip()]
    return [normalize_tool(t) for t in raw_tools]


def convert_hermes(raw: dict[str, Any], idx: int) -> ToolExample:
    convs = raw["conversations"]
    system_msg = next((m["value"] for m in convs if m["from"] == "system"), "")
    user_msg = next((m["value"] for m in convs if m["from"] == "human"), "").strip()
    gpt_msg = next((m["value"] for m in convs if m["from"] == "gpt"), "").strip()

    if not user_msg or not gpt_msg:
        raise ValueError(f"Empty Hermes turn at idx={idx}")

    tools = _extract_hermes_tools(raw, system_msg)
    call_matches = _TOOL_CALL_RE.findall(gpt_msg)
    if call_matches:
        calls = _parse_tool_calls([_parse_structured(block) for block in call_matches])
        return ToolExample(
            id=f"hermes_{raw.get('id', idx)}",
            source="hermes",
            query=user_msg,
            tools=tools,
            tool_calls=calls,
        )
    if "<tool_call>" in gpt_msg:
        raise ValueError(f"Malformed <tool_call> block in Hermes at idx={idx}")
    return ToolExample(
        id=f"hermes_{raw.get('id', idx)}",
        source="hermes",
        query=user_msg,
        tools=tools,
        tool_calls=[],
        refusal_text=gpt_msg,
    )
