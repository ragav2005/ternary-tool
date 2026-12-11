import argparse
import concurrent.futures
import json
import math
import urllib.request
from pathlib import Path
from transformers import AutoTokenizer
from data.schema import ToolExample, normalize_tool
from data.formatting import render_prompt_and_target
from eval.gbnf_builder import build_qwen_tool_gbnf
from train.dev_eval import score_prediction, extract_parsed_tool_calls


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def build_probe_items() -> list[dict]:
    prefixes = ["calc", "get", "fetch", "run", "find", "compute", "parse", "check", "build", "query"]
    novel_mids = [
        "zorvex", "mlarn", "quiblo", "traxen", "velkor",
        "nyxal", "brontu", "keldor", "vortexa", "plimor",
    ]
    common_mids = [
        "user", "order", "price", "weather", "stock",
        "file", "report", "metric", "account", "invoice",
    ]
    suffixes = ["ratio", "index", "score", "value", "total", "status", "count", "limit", "delta", "rate"]

    items = []
    for kind, mids in [("novel", novel_mids), ("common", common_mids)]:
        for i in range(100):
            pre = prefixes[i % 10]
            mid = mids[(i // 10) % 10]
            suf = suffixes[(i + i // 10) % 10]
            fn_name = f"{pre}_{mid}_{suf}"
            x_val = 10 + (i * 7) % 90
            y_val = 2 + (i * 3) % 15
            tool = normalize_tool({
                "type": "function",
                "function": {
                    "name": fn_name,
                    "description": f"Run {fn_name} with numeric inputs alpha and beta.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "alpha": {"type": "integer", "description": "Primary integer input."},
                            "beta": {"type": "integer", "description": "Secondary integer input."},
                        },
                        "required": ["alpha", "beta"],
                    },
                },
            })
            items.append({
                "id": f"probe_{kind}_{i:03d}",
                "kind": kind,
                "fn_name": fn_name,
                "query": f"Use {fn_name} with alpha={x_val} and beta={y_val}.",
                "tools": [tool],
                "gold_calls": [{"name": fn_name, "arguments": {"alpha": x_val, "beta": y_val}}],
            })
    return items


def complete(base_url: str, model: str, prompt: str, grammar: str | None) -> tuple[str, str]:
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": 128,
    }
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    return choice["text"], choice.get("finish_reason", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-FC")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", use_fast=True)
    items = build_probe_items()

    prepared = []
    for it in items:
        ex = ToolExample(
            id=it["id"], source="copy_probe", query=it["query"],
            tools=it["tools"], tool_calls=it["gold_calls"],
        )
        prompt, _ = render_prompt_and_target(ex, tok)
        gbnf = build_qwen_tool_gbnf(it["tools"])
        prepared.append((it, prompt, gbnf))

    def eval_mode(use_gbnf: bool) -> list[dict]:
        def run_one(entry):
            it, prompt, gbnf = entry
            pred, finish_reason = complete(args.base_url, args.model, prompt, gbnf if use_gbnf else None)
            sc = score_prediction(pred, it["gold_calls"], is_irrelevance=False)
            parsed, malformed = extract_parsed_tool_calls(pred)
            pred_name = parsed[0].get("name") if parsed else None
            return {
                "id": it["id"],
                "kind": it["kind"],
                "grammar": use_gbnf,
                "gold_name": it["fn_name"],
                "pred_name": pred_name,
                "name_exact": pred_name == it["fn_name"],
                "ast_exact": bool(sc["exact"]),
                "malformed": bool(malformed),
                "truncated": finish_reason == "length",
            }
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            return list(ex.map(run_one, prepared))

    res_off = eval_mode(False)
    res_on = eval_mode(True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in (res_off + res_on)) + "\n", encoding="utf-8")

    print(f"\n=== Copy Probe: {args.variant} (N=100 novel + 100 common) ===")
    for kind in ["common", "novel"]:
        off_sub = [r for r in res_off if r["kind"] == kind]
        on_sub = [r for r in res_on if r["kind"] == kind]
        n = len(off_sub)
        for label, sub in [("Off", off_sub), ("On ", on_sub)]:
            nk = sum(r["name_exact"] for r in sub)
            ak = sum(r["ast_exact"] for r in sub)
            nlo, nhi = wilson_ci(nk, n)
            alo, ahi = wilson_ci(ak, n)
            mal = sum(r["malformed"] for r in sub)
            tr = sum(r["truncated"] for r in sub)
            print(f"  {kind:6s} GBNF={label}: name={100*nk/n:5.1f}% [{nlo:4.1f}, {nhi:4.1f}] | AST={100*ak/n:5.1f}% [{alo:4.1f}, {ahi:4.1f}] | mal={mal} | trunc={tr}")
        b = sum(1 for o, g in zip(off_sub, on_sub) if o["ast_exact"] and not g["ast_exact"])
        c = sum(1 for o, g in zip(off_sub, on_sub) if not o["ast_exact"] and g["ast_exact"])
        print(f"    McNemar AST (Off->On): improved={c}, regressed={b}, p={mcnemar_exact_p(b, c):.4g}")
        bad_names = [(r["gold_name"], r["pred_name"]) for r in off_sub if not r["name_exact"]][:4]
        if bad_names:
            print(f"    Sample GBNF-Off name errors: {bad_names}")


if __name__ == "__main__":
    main()
