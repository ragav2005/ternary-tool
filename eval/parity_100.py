from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.formatting import render_prompt_and_target
from data.schema import ToolExample
from model.io import load_ternary


def build_100_prompts(tokenizer, n: int = 100) -> list[dict]:
    wb_path = REPO_ROOT / "eval/whiteboard_test.jsonl"
    tools_path = REPO_ROOT / "eval/whiteboard_tools.json"
    raw_tools = json.loads(tools_path.read_text(encoding="utf-8"))
    by_name = {t["function"]["name"]: t for t in raw_tools}

    prompts: list[dict] = []
    with wb_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tnames = r.get("tool_names", ["*"])
            tools = list(by_name.values()) if tnames == ["*"] else [by_name[k] for k in tnames if k in by_name]
            ex = ToolExample(
                id=r["id"],
                source="whiteboard_eval",
                query=r["query"],
                tools=tools,
                tool_calls=r.get("gold_calls", []),
                refusal_text="No available tool fits this request." if r.get("category") == "no-tool" else None,
            )
            prompt_text, _ = render_prompt_and_target(ex, tokenizer)
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            prompts.append({"id": r["id"], "prompt": prompt_text, "token_ids": ids})
            if len(prompts) >= n:
                break

    if len(prompts) < n:
        raise RuntimeError(f"Expected at least {n} prompts, got {len(prompts)}")
    return prompts[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--write-ids", type=Path, default=None)
    ap.add_argument("--ref-out", type=Path, default=None)
    ap.add_argument("--gguf-logits", type=Path, default=None)
    ap.add_argument("--report-out", type=Path, default=Path("results/week11_parity_F.json"))
    ap.add_argument("--n-prompts", type=int, default=100)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf_dir, use_fast=True)
    items = build_100_prompts(tok, n=args.n_prompts)

    if args.write_ids:
        args.write_ids.parent.mkdir(parents=True, exist_ok=True)
        args.write_ids.write_text(
            "\n".join(" ".join(str(x) for x in it["token_ids"]) for it in items) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(items)} prompt token-ID lines to {args.write_ids}")

    if args.ref_out or args.gguf_logits:
        model = load_ternary(args.hf_dir, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
        dev = next(model.parameters()).device
        refs = []
        with torch.no_grad():
            for it in items:
                inp = torch.tensor([it["token_ids"]], dtype=torch.long, device=dev)
                logits = model(inp).logits[0, -1].float().cpu()
                refs.append({"id": it["id"], "token_ids": it["token_ids"], "next_token_logits": logits})
        if args.ref_out:
            args.ref_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(refs, args.ref_out)
            print(f"Saved PyTorch reference logits to {args.ref_out}")

        if args.gguf_logits:
            got = np.fromfile(args.gguf_logits, dtype=np.float32).reshape(len(refs), -1)
            n_vocab = refs[0]["next_token_logits"].numel()
            diffs, cosines, top1_matches = [], [], []
            for i, r in enumerate(refs):
                a = r["next_token_logits"].numpy()
                b = got[i][:n_vocab]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                cos = float(a @ b / denom) if denom > 0 else 0.0
                diff = float(np.abs(a - b).max())
                ok = int(a.argmax()) == int(b.argmax())
                diffs.append(diff)
                cosines.append(cos)
                top1_matches.append(int(ok))

            summary = {
                "n_prompts": len(refs),
                "max_abs_diff_mean": float(np.mean(diffs)),
                "max_abs_diff_worst": float(np.max(diffs)),
                "cosine_mean": float(np.mean(cosines)),
                "cosine_worst": float(np.min(cosines)),
                "top1_match_rate": float(np.mean(top1_matches)),
                "top1_mismatches": int(len(refs) - sum(top1_matches)),
            }
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
