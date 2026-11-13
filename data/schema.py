from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolExample:
    id: str
    source: str  # "xlam_60k" | "xlam_irrelevance" | "hermes"
    query: str
    tools: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    refusal_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "query": self.query,
            "tools": self.tools,
            "tool_calls": self.tool_calls,
            "refusal_text": self.refusal_text,
        }


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _map_type_expr(type_str: str) -> dict[str, Any]:
    top_parts = _split_top_level(type_str.strip())
    expr = top_parts[0] if top_parts else "string"
    low = expr.lower()

    if low.startswith("optional[") and expr.endswith("]"):
        return _map_type_expr(expr[9:-1])

    base = low.split("[", 1)[0].strip()
    inner = expr[len(base) + 1 : -1].strip() if "[" in expr and expr.endswith("]") else ""

    if base in ("list", "array", "tuple", "set", "sequence", "iterable"):
        res: dict[str, Any] = {"type": "array"}
        if inner:
            elem_parts = _split_top_level(inner)
            if elem_parts:
                res["items"] = _map_type_expr(elem_parts[0])
        return res
    if base in ("dict", "object", "mapping", "json"):
        return {"type": "object"}
    if base in ("int", "integer"):
        return {"type": "integer"}
    if base in ("float", "number", "double", "decimal"):
        return {"type": "number"}
    if base in ("bool", "boolean"):
        return {"type": "boolean"}
    if base == "union" and inner:
        union_parts = [p for p in _split_top_level(inner) if p.strip().lower() != "none"]
        u_lows = [p.strip().lower() for p in union_parts]
        if u_lows and any(u.startswith(("float", "number")) for u in u_lows) and all(
            u.startswith(("int", "float", "number")) for u in u_lows
        ):
            return {"type": "number"}
        if union_parts:
            return _map_type_expr(union_parts[0])
    return {"type": "string"}


def _normalize_parameters(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}, "required": []}
    if params.get("type") == "object" and "properties" in params:
        out = dict(params)
        out.setdefault("required", [])
        return out

    # Flat xLAM parameter map -> standard JSON Schema object
    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, pspec in params.items():
        if not isinstance(pspec, dict):
            properties[pname] = {"type": "string"}
            continue
        prop = dict(pspec)
        type_str = str(prop.get("type", "string")).strip()
        top_parts = _split_top_level(type_str)
        is_optional = (
            any("optional" in p.lower() for p in top_parts[1:])
            or type_str.lower().startswith("optional[")
            or "default" in prop
        )
        mapped = _map_type_expr(type_str)
        prop["type"] = mapped["type"]
        if "items" in mapped and "items" not in prop:
            prop["items"] = mapped["items"]
        properties[pname] = prop
        if not is_optional:
            required.append(pname)
    return {"type": "object", "properties": properties, "required": required}


def normalize_tool(raw: dict[str, Any]) -> dict[str, Any]:
    if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
        fn = dict(raw["function"])
    else:
        fn = {
            "name": raw["name"],
            "description": raw.get("description", ""),
            "parameters": raw.get("parameters", {}),
        }
    fn["parameters"] = _normalize_parameters(fn.get("parameters"))
    return {"type": "function", "function": fn}


def validate_tool_call_schema(example: ToolExample) -> None:
    declared: dict[str, dict[str, Any]] = {}
    for t in example.tools:
        fn = t.get("function", {})
        name = fn.get("name")
        if not name:
            raise ValueError(f"Tool missing name in {example.id}")
        declared[str(name)] = fn.get("parameters", {})
    if not declared:
        raise ValueError(f"Empty tools list in {example.id}")

    for call in example.tool_calls:
        cname = call["name"]
        if cname not in declared:
            raise ValueError(f"Undeclared tool call {cname!r} in {example.id}")
        params = declared[cname]
        props = params.get("properties", {})
        req = params.get("required", [])
        args = call.get("arguments", {})
        extra = set(args.keys()) - set(props.keys())
        if extra:
            raise ValueError(f"Unknown arg keys {sorted(extra)} for {cname} in {example.id}")
        missing_req = set(req) - set(args.keys())
        if missing_req:
            raise ValueError(f"Missing required args {sorted(missing_req)} for {cname} in {example.id}")
