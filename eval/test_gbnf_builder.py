import json
import os
import subprocess
import tempfile

import pytest

from gbnf_builder import build_qwen_tool_gbnf

VALIDATOR = os.environ.get("GBNF_VALIDATOR", "llama.cpp/build/bin/test-gbnf-validator")


def accepts(grammar: str, text: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        g, t = os.path.join(d, "g.gbnf"), os.path.join(d, "t.txt")
        with open(g, "w") as f:
            f.write(grammar)
        with open(t, "w") as f:
            f.write(text)
        out = subprocess.run([VALIDATOR, g, t], capture_output=True, text=True)
        log = out.stdout + out.stderr
        assert "Failed to parse grammar" not in log, log
        return "Input string is valid" in log


def call(name, args, indent=None):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, indent=indent) + "\n</tool_call>"


def fn(name, props, required=()):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "dict", "properties": props, "required": list(required)}}}


SMALL = [fn("get_weather", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"])]
BIG = [fn("book_ride", {k: {"type": "string"} for k in ["pickup", "dropoff", "time", "car", "note"]}, ["pickup", "dropoff"])]
OPT_FIRST = [fn("f", {k: {"type": "integer"} for k in "abcde"}, ["c"])]
NO_REQ = [fn("g", {k: {"type": "string"} for k in "abcde"})]

CASES = [
    # (id, tools, output, should_accept)
    ("valid-call", SMALL, call("get_weather", {"city": "Chennai", "unit": "c"}), True),
    ("keys-reordered-small", SMALL, call("get_weather", {"unit": "c", "city": "Chennai"}), True),
    ("missing-required", SMALL, call("get_weather", {"unit": "c"}), False),
    ("unknown-function", SMALL, call("get_wether", {"city": "x"}), False),
    ("enum-violation", SMALL, call("get_weather", {"city": "x", "unit": "kelvin"}), False),
    ("parallel-calls", SMALL, call("get_weather", {"city": "a"}) + "\n" + call("get_weather", {"city": "b"}), True),
    ("plain-text", SMALL, "None of these tools can answer that.", True),
    ("plain-text-with-angle-bracket", SMALL, "Use a <table> element.", True),
    ("empty-output", SMALL, "", False),
    ("runaway-whitespace", SMALL, " " * 200 + call("get_weather", {"city": "x"}), False),
    ("text-before-call", SMALL, "Sure! " + call("get_weather", {"city": "x"}), False),
    ("big-valid", BIG, call("book_ride", {"pickup": "a", "dropoff": "b", "time": "9"}), True),
    ("big-missing-required", BIG, call("book_ride", {"pickup": "a", "time": "9"}), False),
    ("big-duplicate-key", BIG, '<tool_call>\n{"name": "book_ride", "arguments": {"pickup": "a", "pickup": "b", "dropoff": "c"}}\n</tool_call>', False),
    ("big-only-optional", BIG, call("book_ride", {"note": "x"}), False),
    ("optional-before-required", OPT_FIRST, call("f", {"a": 1, "c": 3}), True),
    ("no-required-empty", NO_REQ, call("g", {}), True),
    ("no-required-last-key-only", NO_REQ, call("g", {"e": "x"}), True),
    ("pretty-printed", OPT_FIRST, call("f", {"a": 1, "c": 3}, indent=2), True),
]


@pytest.mark.parametrize("tools,text,want", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_grammar(tools, text, want):
    assert accepts(build_qwen_tool_gbnf(tools), text) is want
