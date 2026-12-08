from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

PROJ_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def verify_snapped_hf(hf_dir: Path) -> None:
    for req in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (hf_dir / req).exists():
            raise FileNotFoundError(f"Missing required file in {hf_dir}: {req}")

    shards = sorted(hf_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {hf_dir}")

    state = {}
    for shard in shards:
        state.update(load_file(shard))

    subln = [k for k in state if "sub_norm" in k]
    if not subln:
        raise ValueError(f"{hf_dir} has 0 SubLN tensors; refusing to export.")

    checked = 0
    for k, v in state.items():
        if k.endswith(PROJ_SUFFIXES):
            uniq = len(torch.unique(v))
            if uniq > 3:
                raise ValueError(
                    f"Tensor {k} has {uniq} unique values (expected <= 3 snapped ternary weights)."
                )
            checked += 1
    if checked == 0:
        raise ValueError(f"No transformer projection weights found in {hf_dir}")
    print(f"[preflight ok] {hf_dir}: {len(state)} tensors, {len(subln)} SubLN, {checked} ternary projections")


def verify_tq2_gguf(gguf_path: Path, llama_dir: Path, expected_emb: str = "Q6_K") -> None:
    sys.path.insert(0, str(llama_dir / "gguf-py"))
    from gguf import GGUFReader

    reader = GGUFReader(str(gguf_path))
    by_name = {t.name: t.tensor_type.name for t in reader.tensors}
    got_emb = by_name.get("token_embd.weight")
    assert got_emb == expected_emb, f"Expected {expected_emb} embeddings, got {got_emb}"
    subln = [k for k, v in by_name.items() if "sub_norm" in k and v == "F32"]
    assert subln, "Missing F32 SubLN tensors in quantized GGUF"
    tq2 = [k for k, v in by_name.items() if v == "TQ2_0"]
    assert tq2, "No TQ2_0 tensors found in quantized GGUF"
    print(f"[gguf ok] {gguf_path}: {len(by_name)} tensors, token_embd={expected_emb}, {len(subln)} SubLN(F32), {len(tq2)} TQ2_0")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hf_dir", type=Path, help="Path to best_snapped directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for GGUFs")
    parser.add_argument("--name", required=True, help="Output file prefix (e.g. warmup-500m)")
    parser.add_argument("--llama-dir", type=Path, default=Path("llama.cpp"))
    parser.add_argument("--emb-type", choices=["q6_k", "q8_0"], default="q6_k", help="Token embedding quant type")
    parser.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF")
    args = parser.parse_args()

    verify_snapped_hf(args.hf_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = args.out_dir / f"{args.name}-f16.gguf"
    tq2_path = args.out_dir / f"{args.name}-tq2_0.gguf"

    subprocess.run(
        [sys.executable, str(args.llama_dir / "convert_hf_to_gguf.py"), str(args.hf_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [
            str(args.llama_dir / "build/bin/llama-quantize"),
            "--token-embedding-type", args.emb_type,
            str(f16_path),
            str(tq2_path),
            "TQ2_0",
        ],
        check=True,
    )
    verify_tq2_gguf(tq2_path, args.llama_dir, expected_emb=args.emb_type.upper())
    if not args.keep_f16:
        f16_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
