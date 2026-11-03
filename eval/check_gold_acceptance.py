import json
import sys
from pathlib import Path
from typing import Any

from gbnf_builder import build_qwen_tool_gbnf
from test_gbnf_builder import accepts


def _unwrap_choice_list(val: Any, schema: dict[str, Any] | None) -> Any:
    """Unwrap a BFCL possible_answer alternatives list [alt1, alt2, ...] into a single JSON node."""
    schema = schema or {}
    if not isinstance(val, list) or not val:
        return _unwrap_json_node(val, schema)

    stype = schema.get("type")
    enum_vals = schema.get("enum") or []
    pool = val
    # For non-string types, "" in BFCL possible_answer is an omission sentinel, not a literal value
    if stype != "string" and "" not in enum_vals:
        non_empty = [x for x in val if x != ""]
        if non_empty:
            pool = non_empty

    if stype in ("array", "tuple") and not isinstance(pool[0], (list, tuple)):
        choice = pool
    else:
        choice = pool[0]
    return _unwrap_json_node(choice, schema)


def _unwrap_json_node(node: Any, schema: dict[str, Any] | None) -> Any:
    """Convert an already-selected BFCL ground-truth node into valid JSON."""
    schema = schema or {}

    if isinstance(node, dict):
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        out = {}
        for k, v in node.items():
            sub_schema = props.get(k, {})
            if isinstance(v, list) and "" in v and k not in required:
                continue
            out[k] = _unwrap_choice_list(v, sub_schema)
        return out

    if isinstance(node, list):
        items = schema.get("items")
        if isinstance(items, dict):
            return [_unwrap_json_node(elem, items) for elem in node]
        if isinstance(items, list):
            return [
                _unwrap_json_node(elem, items[i] if i < len(items) else {})
                for i, elem in enumerate(node)
            ]
        return [_unwrap_json_node(elem, {}) for elem in node]

    return node


def format_gold_as_qwen(gt_calls: list[dict[str, Any]], functions: list[dict[str, Any]]) -> str:
    fn_schemas = {}
    for item in functions:
        fn = item.get("function", item)
        fn_schemas[fn["name"]] = fn.get("parameters") or {}

    blocks = []
    for call_obj in gt_calls:
        for fn_name, raw_args in call_obj.items():
            unwrapped_args = _unwrap_json_node(raw_args, fn_schemas.get(fn_name, {}))
            payload = json.dumps({"name": fn_name, "arguments": unwrapped_args}, ensure_ascii=False)
            blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def main(q_path: str, a_path: str) -> None:
    qs = {json.loads(l)["id"]: json.loads(l) for l in Path(q_path).read_text(encoding="utf-8").splitlines() if l.strip()}
    ans = {json.loads(l)["id"]: json.loads(l) for l in Path(a_path).read_text(encoding="utf-8").splitlines() if l.strip()}

    accepted = 0
    rejected = []
    for tid, a_row in ans.items():
        q_row = qs[tid]
        gbnf = build_qwen_tool_gbnf(q_row["function"])
        gold_text = format_gold_as_qwen(a_row["ground_truth"], q_row["function"])
        if accepts(gbnf, gold_text):
            accepted += 1
        else:
            rejected.append(tid)

    print(f"{accepted}/{len(ans)} gold answers accepted")
    for tid in rejected:
        print(f"  rejected: {tid}")
    if rejected:
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
