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


def _normalize_parameters(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}, "required": []}
    if params.get("type") == "object" and "properties" in params:
        out = dict(params)
        out.setdefault("required", [])
        return out

    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, pspec in params.items():
        if not isinstance(pspec, dict):
            properties[pname] = {"type": "string"}
            continue
        prop = dict(pspec)
        type_str = str(prop.get("type", "string")).strip()
        is_optional = "optional" in type_str.lower() or "default" in prop
        clean_type = type_str.split(",")[0].strip().lower()
        type_map = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}
        prop["type"] = type_map.get(clean_type, clean_type or "string")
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
