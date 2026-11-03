import itertools
import json
import re
from typing import Any


def _gbnf_literal(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _not_prefix_of(tag: str) -> str:
    """GBNF for a '<' that does not start `tag`: '<' then any char that breaks the match."""
    def esc(c: str) -> str:
        return "\\" + c if c in "\\]^-[" else c

    expr = ""
    for i in range(len(tag) - 1, 0, -1):
        c = tag[i]
        miss = f"[^{esc(c)}]"
        expr = miss if not expr else f"({miss} | {_gbnf_literal(c)} {expr})"
    return f"{_gbnf_literal(tag[0])} {expr}"


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9-]", "-", name.lower()).strip("-") or "rule"


class GBNFCompiler:
    def __init__(self) -> None:
        self.rules: dict[str, str] = {}
        self._counter = 0

    def _next_name(self, prefix: str) -> str:
        self._counter += 1
        return f"{_sanitize_name(prefix)}-{self._counter}"

    def compile_schema(self, schema: dict[str, Any] | None, prefix: str = "val") -> str:
        if not schema or not isinstance(schema, dict):
            return "json-value"

        if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
            rule_name = self._next_name(f"{prefix}-enum")
            alts = [_gbnf_literal(json.dumps(v, ensure_ascii=False)) for v in schema["enum"]]
            self.rules[rule_name] = " | ".join(dict.fromkeys(alts))
            return rule_name

        for union_key in ("anyOf", "oneOf"):
            if union_key in schema and isinstance(schema[union_key], list) and schema[union_key]:
                rule_name = self._next_name(f"{prefix}-union")
                branches = [self.compile_schema(sub, f"{prefix}-b{i}") for i, sub in enumerate(schema[union_key])]
                self.rules[rule_name] = " | ".join(dict.fromkeys(branches))
                return rule_name

        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            rule_name = self._next_name(f"{prefix}-typelist")
            branches = [
                self.compile_schema({**schema, "type": t}, f"{prefix}-{t}")
                for t in schema_type
            ]
            self.rules[rule_name] = " | ".join(dict.fromkeys(branches))
            return rule_name

        if schema_type == "string":
            return "json-string"
        if schema_type == "integer":
            return "json-integer"
        if schema_type in ("number", "float"):
            return "json-number"
        if schema_type == "boolean":
            return "json-boolean"
        if schema_type == "null":
            return "json-null"

        if schema_type in ("array", "tuple"):
            rule_name = self._next_name(f"{prefix}-arr")
            items = schema.get("items")
            if isinstance(items, dict):
                item_rule = self.compile_schema(items, f"{prefix}-item")
                self.rules[rule_name] = f'"[" ws ({item_rule} (ws "," ws {item_rule})*)? ws "]"'
            elif isinstance(items, list) and items:
                seq = ' ws "," ws '.join(
                    self.compile_schema(sub, f"{prefix}-t{i}") for i, sub in enumerate(items)
                )
                self.rules[rule_name] = f'"[" ws {seq} ws "]"'
            else:
                self.rules[rule_name] = '"[" ws (json-value (ws "," ws json-value)*)? ws "]"'
            return rule_name

        if schema_type in ("object", "dict") or "properties" in schema:
            return self._compile_object(schema, prefix)

        return "json-value"

    def _compile_object(self, schema: dict[str, Any], prefix: str) -> str:
        props = schema.get("properties")
        if not isinstance(props, dict):
            return "json-object"
        if len(props) == 0:
            rule_name = self._next_name(f"{prefix}-emptyobj")
            self.rules[rule_name] = '"{" ws "}"'
            return rule_name

        required_set = set(schema.get("required") or [])
        prop_rules: dict[str, str] = {}
        for k, v_schema in props.items():
            p_rule = self._next_name(f"{prefix}-kv-{k}")
            val_rule = self.compile_schema(v_schema if isinstance(v_schema, dict) else {}, f"{prefix}-{k}")
            key_lit = _gbnf_literal(json.dumps(k, ensure_ascii=False))
            self.rules[p_rule] = f'{key_lit} ws ":" ws {val_rule}'
            prop_rules[k] = p_rule

        all_keys = list(props.keys())
        req_keys = [k for k in all_keys if k in required_set]
        opt_keys = [k for k in all_keys if k not in required_set]

        rule_name = self._next_name(f"{prefix}-obj")
        if len(all_keys) <= 4:
            alts: list[str] = []
            for r in range(len(opt_keys) + 1):
                for opt_sub in itertools.combinations(opt_keys, r):
                    chosen = req_keys + list(opt_sub)
                    if not chosen:
                        alts.append('"{" ws "}"')
                    else:
                        for perm in itertools.permutations(chosen):
                            joined = ' ws "," ws '.join(prop_rules[k] for k in perm)
                            alts.append('"{" ws ' + joined + ' ws "}"')
            self.rules[rule_name] = " | ".join(dict.fromkeys(alts))
        else:
            first_req = next((i for i, k in enumerate(all_keys) if k in required_set), len(all_keys) - 1)
            alts = []
            for j in range(first_req + 1):
                parts = [prop_rules[all_keys[j]]]
                for k in all_keys[j + 1:]:
                    piece = 'ws "," ws ' + prop_rules[k]
                    parts.append(piece if k in required_set else "(" + piece + ")?")
                alts.append('"{" ws ' + " ".join(parts) + ' ws "}"')
            if not req_keys:
                alts.append('"{" ws "}"')
            self.rules[rule_name] = " | ".join(alts)
        return rule_name


def build_qwen_tool_gbnf(tools: list[dict[str, Any]] | None) -> str:
    base_rules = [
        r'ws ::= | " " | "\n" [ \t]{0,20}',
        "plain-text ::= plain-chunk+",
        "plain-chunk ::= [^<] | " + _not_prefix_of("<tool_call>"),
        r'json-value ::= json-string | json-number | json-boolean | json-null | json-array | json-object',
        r'json-string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""',
        r'json-integer ::= "-"? ("0" | [1-9] [0-9]*)',
        r'json-number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?',
        r'json-boolean ::= "true" | "false"',
        r'json-null ::= "null"',
        r'json-array ::= "[" ws (json-value (ws "," ws json-value)*)? ws "]"',
        r'json-object ::= "{" ws (json-string ws ":" ws json-value (ws "," ws json-string ws ":" ws json-value)*)? ws "}"',
    ]

    if not tools:
        return "\n".join(["root ::= ws plain-text ws", *base_rules]) + "\n"

    compiler = GBNFCompiler()
    call_variants: list[str] = []

    for idx, item in enumerate(tools):
        fn = item.get("function", item) if isinstance(item, dict) else {}
        fn_name = fn.get("name", "")
        if not fn_name:
            continue
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        args_rule = compiler.compile_schema(params, f"fn{idx}-{fn_name}")
        name_lit = _gbnf_literal(json.dumps(fn_name, ensure_ascii=False))
        call_rule = f"tool-call-json-{idx}"
        compiler.rules[call_rule] = (
            '"{" ws "\\"name\\"" ws ":" ws ' + name_lit + ' ws "," ws "\\"arguments\\"" ws ":" ws ' + args_rule + ' ws "}"'
        )
        call_variants.append(call_rule)

    if not call_variants:
        return "\n".join(["root ::= ws plain-text ws", *base_rules]) + "\n"

    header = [
        "root ::= ws (tool-call-list | plain-text) ws",
        "tool-call-list ::= tool-call (ws tool-call)*",
        'tool-call ::= "<tool_call>" ws tool-call-json ws "</tool_call>"',
        f"tool-call-json ::= {' | '.join(call_variants)}",
    ]
    custom = [f"{k} ::= {v}" for k, v in compiler.rules.items()]
    return "\n".join([*header, *custom, *base_rules]) + "\n"
