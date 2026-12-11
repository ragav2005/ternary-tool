# ternary-tool
 
**1.58-bit ternary quantization-aware training (QAT) of `Qwen/Qwen3-0.6B` for structured tool calling, with `llama.cpp` CPU inference and schema-constrained (GBNF) decoding.**
 
[![Code License](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen%2FQwen3--0.6B-purple.svg)](https://huggingface.co/Qwen/Qwen3-0.6B)
[![Teacher](https://img.shields.io/badge/Teacher-Qwen%2FQwen3--4B-indigo.svg)](https://huggingface.co/Qwen/Qwen3-4B)
[![Runtime](https://img.shields.io/badge/Runtime-llama.cpp%20(TQ2__0%20%2B%20GBNF)-orange.svg)](https://github.com/ggml-org/llama.cpp)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwen3--0.6b--ternary--tool--calling-yellow.svg)](https://huggingface.co/ragavvignes/qwen3-0.6b-ternary-tool-calling)
 
---
 
## Summary
 
This project converts `Qwen3-0.6B` to ternary weights ({-1, 0, +1}, BitNet b1.58 style), distils it for tool calling, exports it to `llama.cpp`'s `TQ2_0` format, and measures accuracy, size and CPU speed against FP16 and 4-bit baselines.
 
At 0.6B parameters and a 500M-token ternary warm-up, the ternary models (`E`, `F`) reach about **69% dev accuracy on tool schemas seen in training**. With schema-derived GBNF grammars at decode time, they reach **52-53% BFCL v4 AST accuracy** (**+19 to +21 points** over unconstrained decoding, at ~2% throughput cost). The 4-bit baseline (`D`, `Q4_K_M`) reaches **75.5%**. Unconstrained ternary accuracy on unseen schemas is ~33%; the failure analysis is in [Key findings](#key-findings).
 
On a laptop CPU, the ternary GGUF is **38% smaller** than the 4-bit one (230.8 vs 372.7 MiB) and generates tokens **1.43–1.48× faster**.
 
---
 
## Variants
 
| ID | Description | Weights | Stage-2 loss |
|---|---|---|---|
| `A` | `Qwen3-4B` (teacher), untuned | F16 | — |
| `B` | `Qwen3-0.6B`, untuned | F16 | — |
| `C` | `Qwen3-0.6B`, distilled, full precision | F16 | KL + CE |
| `D` | `C`, post-training quantized | `Q4_K_M` | (from `C`) |
| `E` | Ternary warm-up + distillation | `TQ2_0` + `Q6_K` embeddings | CE only |
| `F` | Ternary warm-up + distillation | `TQ2_0` + `Q6_K` embeddings | KL + CE |
 
---
 
## Method
 
```mermaid
flowchart TD
    A["Qwen/Qwen3-0.6B (FP16)"] --> B["Stage 1: ternary warm-up<br/>500M tokens · BitLinear + SubLN"]
    T["Qwen/Qwen3-4B teacher<br/>cached top-32 log-probs"] --> C2
    B --> C1["Stage 2 (E): CE"]
    B --> C2["Stage 2 (F): KL + CE"]
    C1 & C2 --> D["Export: snapped ternary weights<br/>GGUF TQ2_0 + tied Q6_K embeddings"]
    D --> E["llama.cpp CPU runtime<br/>qwen3-subln.patch + per-request GBNF"]
```
 
### Ternary layers
- All attention (`q/k/v/o_proj`) and MLP (`gate/up/down_proj`) projections are replaced by `BitLinear`: absmean ternary weights `W_q ∈ {-γ, 0, +γ}` with one scale per matrix, per-token 8-bit absmax activations, and straight-through-estimator gradients over FP32 shadow weights.
- **SubLN:** an RMSNorm (initialised to 1) is inserted before `o_proj` and `down_proj` in every block, 56 in total (+0.14M parameters). `export/qwen3-subln.patch` adds these tensors (`attn_sub_norm`, `ffn_sub_norm`) to `llama.cpp`'s converter and Qwen3 graph.
- Embeddings, norms and the (tied) LM head stay full precision during training.
 
### Stage 1: ternary warm-up
- Continued pre-training from `Qwen3-0.6B` on 500M tokens (≈69% English, 28% code, 2.5% JSON), packed into 2,048-token sequences.
- Peak learning rate **1.5e-4**, chosen from 20M-token pilots at 1.5e-4, 3e-4 and 5e-4; cosine decay to zero, gradient clipping at 1.0.
 
### Stage 2: tool-calling distillation
- **Data:** 10,000 examples rendered in Qwen3's tool-call chat format (`enable_thinking=False`): 6,000 from `xlam-function-calling-60k`, 2,000 xLAM irrelevance (no-tool) examples, 2,000 Hermes function-calling examples. Deduplicated against BFCL (exact and near-duplicate): 0 overlaps remaining. 5% held out as a dev split.
- **Teacher:** top-32 log-probabilities from `Qwen3-4B`, cached per assistant token (normalised over the full vocabulary). Teacher and student tokenizers are identical.
- **Loss:** cross-entropy with weight 2.0 on function-name and argument-value tokens, plus (for `C` and `F`) forward KL over the top-32 tokens and a tail bucket, weight 0.5, τ = 1. Irrelevance rows use CE only, because the teacher's first token was `<tool_call>` on 7.25% of them.
- 3 epochs, learning rate 5e-5, max sequence length 1,344. Checkpoints chosen by dev AST accuracy, never by BFCL.
 
### Export
- Ternary projections are snapped and packed into `TQ2_0` (2.06 bits per weight). The 151,936-token embedding table is stored at `Q6_K` and shared with the LM head (no duplicate `output.weight`).
- **Parity check:** PyTorch vs `llama.cpp` on 100 prompts: mean logit cosine 0.9964, top-1 agreement 98%.
 
### GBNF decoding (`eval/gbnf_builder.py`)
For each request, the tool definitions in the prompt are compiled into a GBNF grammar that enforces the `<tool_call>` framing, restricts `"name"` to the functions offered, and enforces argument keys and JSON value types. A plain-text branch allows refusals. Every BFCL gold answer in the evaluated splits is accepted by its grammar (800/800).
 
---
 
## Results
 
### Tool-calling accuracy (BFCL v4 AST, N = 1,040, greedy)
 
Evaluated on four BFCL v4 splits (`simple_python` 400, `multiple` 200, `parallel` 200, `irrelevance` 240; 1,040 prompts) with greedy decoding (`temperature = 0`). Per-split results, 95% Wilson confidence intervals and paired McNemar p-values are in `results/results.jsonl`.
 
| Variant | Format | Objective | GBNF off (mean AST) | GBNF on (mean AST) | GBNF gain | Relative to `D`¹ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`A`** (Qwen3-4B) | `F16` | Untuned teacher | **92.69%** | 92.52% | −0.17 pp | 122.7% |
| **`B`** (Qwen3-0.6B) | `F16` | Untuned base | 79.29% | **80.44%** | +1.15 pp | 106.5% |
| **`C`** (distilled) | `F16` | KL + CE from Qwen3-4B | 76.36% | — ² | — | 101.1% |
| **`D`** (distilled, 4-bit) | `Q4_K_M` | PTQ of `C` | 75.52% | — ² | — | 100.0% (ref) |
| **`E`** (ternary, CE) | `TQ2_0` + `Q6_K` emb | 500M warm-up + CE | 32.56% | **53.46%** | **+20.90 pp** | 70.8% |
| **`F`** (ternary, KL + CE) | `TQ2_0` + `Q6_K` emb | 500M warm-up + KL + CE | 33.00% | **52.15%** | **+19.15 pp** | 69.1% |
 
¹ Each variant's best measured mean divided by `D`'s grammar-off mean (75.52%).
² `C` and `D` were not evaluated with grammar. For the full-precision 0.6B model (`B`) grammar changed the mean by only +1.15 pp, so a large change for `C`/`D` is unlikely, but it was not measured.
 
Per split (grammar off / on):
 
| Variant | simple | multiple | parallel | irrelevance |
|---|---:|---:|---:|---:|
| `A` | 95.50 / 95.50 | 93.50 / 92.50 | 93.00 / 92.50 | 88.75 / 89.58 |
| `B` | 83.75 / 84.00 | 80.00 / 82.00 | 65.50 / 67.00 | 87.92 / 88.75 |
| `C` | 86.25 / — | 88.50 / — | 76.50 / — | 54.17 / — |
| `D` | 85.50 / — | 88.50 / — | 73.50 / — | 54.58 / — |
| `E` | 28.00 / 55.50 | 21.00 / 55.00 | 17.50 / 40.00 | 63.75 / 63.33 |
| `F` | 31.75 / 55.75 | 21.50 / 54.50 | 17.50 / 37.50 | 61.25 / 60.83 |
 
- **Distillation (`B` → `C`)** improves `simple` (+2.5), `multiple` (+8.5) and `parallel` (+11.0), but irrelevance drops from 87.9% to 54.2%: the distilled model calls tools when it should abstain. Overall, `C` is below untuned `B`.
- **4-bit PTQ (`C` → `D`)** keeps 98.9% of `C`'s accuracy.
- **Grammar on `E` / `F`:** gains are significant on every tool-calling split (paired McNemar, p < 10⁻¹¹; 225 items improved vs 2 regressed for `E`, 203 vs 1 for `F`). `wrong_func_name` failures on `simple` fall from 148 to 0. Irrelevance is unchanged.
- **CE vs KL + CE:** no measurable difference between `E` and `F` (one seed).
- `E` / `F` irrelevance scores are not evidence of better abstention: models that often fail to produce a valid call also "pass" irrelevance more often.
 
### Size and CPU speed (`D` vs `F`)
 
AMD Ryzen 7 5700U (8 cores / 16 threads, AVX2), CPU only (`-ngl 0`), `llama.cpp` `ef6bc6f36`. `llama-bench`: mean ± SD over 5 repetitions, `-p 512 -n 128`.
 
| Metric | `D` (`Q4_K_M`) | `F` (`TQ2_0` + `Q6_K`, tied) | Ratio |
|---|---:|---:|---:|
| GGUF size | 372.65 MiB | **230.79 MiB** | −38.1% |
| Parameters | 596.05 M | 596.19 M | +0.14 M (SubLN) |
| Prompt, 4 threads (pp512) | 252.4 ± 57.0 t/s | 271.1 ± 61.7 t/s | 1.07× |
| Generation, 4 threads (tg128) | 53.6 ± 8.7 t/s | **76.5 ± 13.6 t/s** | **1.43×** |
| Prompt, 8 threads (pp512) | 370.3 ± 63.0 t/s | 391.2 ± 34.4 t/s | 1.06× |
| Generation, 8 threads (tg128) | 58.2 ± 8.6 t/s | **86.1 ± 16.3 t/s** | **1.48×** |
| Grammar overhead (real BFCL prompts) | — | 78.1 → 76.3 t/s | −2.3% |
 
The tied `F` GGUF matches the earlier untied export on greedy outputs. At this size the `Q6_K` embedding table (~122 MiB) is about half of the ternary file, which limits how much ternary weights can save at 0.6B.
 
---
 
## Key findings
 
1. **In-distribution vs out-of-distribution.** On dev examples whose tools appear in training, `E` / `F` score **69.8%**, above untuned `B` (62.6%). On dev examples with unseen tools they fall to **30.4–31.6%**, while `B` keeps **57.0%**. 79% of dev gold calls appear verbatim in the training set, so dev accuracy mostly measured memorised tools.
2. **The failure is identifier copying, not formatting.** On BFCL `simple`, 96% of `F`'s outputs are valid tool-call JSON. Of 273 failures, 148 are wrong function names (e.g. `calculatearea` for `calculate_triangle_area`), while argument extraction is often correct.
3. **Controlled copy probe (N = 200).** Asked to call tools with novel identifiers, `B` copies them correctly 100% of the time; `E` and `F` manage 70% and 78%. With GBNF both reach 100% (McNemar p = 1.9 × 10⁻⁹ and 4.8 × 10⁻⁷).
4. **What grammar cannot fix.** After GBNF, 85–90% of remaining `simple` failures are wrong argument values. Grammar constrains structure and names, not content.
 
---
 
## Limitations
 
- **One training seed (42).** Confidence intervals and p-values reflect evaluation sampling, not training variance.
- **Training budget.** The ternary warm-up used 500M tokens and raised validation perplexity from 21.6 to 44.9. The results cannot separate a capacity limit of 1.58-bit weights at 0.6B from an insufficient training budget; longer warm-ups were not tested.
- **Warm-up data ordering.** Shards were read in order and were not shuffled across sources, so the last ~15% of the warm-up was a different text mix from the rest.
- **Dev split overlap.** Most dev tools also appear in training, so checkpoint selection favoured memorisation and did not reveal the out-of-distribution gap.
- **Sequence length.** Stage 2 trained at 1,344 tokens; some long multi-tool prompts exceed this.
- **Coverage.** `C` and `D` were not evaluated with grammar. Speed was measured on one CPU.
 
---
 
## Repository structure
 
```text
ternary-tool/
├── model/                     # BitLinear, SubLN, patch_qwen3, ternary export/load
├── train/                     # warm-up, distillation, loss, data, dev evaluation
├── configs/                   # stage-1 and stage-2 hyperparameters
├── eval/
│   ├── gbnf_builder.py        # tool schema → GBNF compiler
│   └── ...                    # BFCL harness, grammar proxy, copy probe
├── export/
│   ├── qwen3-subln.patch      # llama.cpp patch for Qwen3 SubLN
│   ├── export_gguf.py         # snapped HF checkpoint → F16 → TQ2_0 GGUF
│   ├── compare_parity.py      # PyTorch vs llama.cpp logit parity
│   ├── dump_logits.cpp        # GGUF logit dump
│   └── greedy_gguf.cpp        # GGUF greedy-decoding check
├── results/
│   ├── results.jsonl          # all evaluation results
│   ├── week11_parity_F.json   # export parity
│   └── run_cards/             # per-run configuration and metrics
└── decisions.md               # engineering log and design decisions
```
 
Checkpoints and GGUF files are hosted on Hugging Face, not in Git.
 
---
 
## Reproduction
 
### 1. Environment and patched `llama.cpp`
 
```bash
git clone https://github.com/ragavvignes/ternary-tool.git
cd ternary-tool
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
 
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout ef6bc6f36
git apply ../export/qwen3-subln.patch
cmake -B build -DGGML_NATIVE=ON
cmake --build build --config Release -j "$(nproc)"
cd ..
```
 
### 2. Download the models
 
```bash
huggingface-cli download ragavvignes/qwen3-0.6b-ternary-tool-calling \
  --include "gguf/*" --local-dir export/week11_gguf
```
 
Or export from a snapped checkpoint:
 
```bash
python export/export_gguf.py \
  --hf-dir checkpoints/F-seed42/best_snapped \
  --out-dir export/week11_gguf \
  --name F-seed42-q6k \
  --emb-type q6_k \
  --llama-dir ./llama.cpp
```
 
### 3. CPU benchmark
 
```bash
./llama.cpp/build/bin/llama-bench \
  -m export/week11_gguf/D-seed42-q4_k_m.gguf \
  -m export/week11_gguf/F-seed42-q6k-tq2_0-tied.gguf \
  -t 4,8 -p 512 -n 128 -r 10 -ngl 0
```
 
Use physical core counts; hyperthreaded counts add variance.
 
### 4. BFCL evaluation with grammar
 
```bash
./llama.cpp/build/bin/llama-server \
  -m export/week11_gguf/F-seed42-q6k-tq2_0-tied.gguf \
  --port 8080 -c 4096 -t 4 -ngl 0 &
 
python -m eval.grammar_proxy --upstream http://127.0.0.1:8080 --port 8090 &
# point the BFCL harness at http://127.0.0.1:8090 (grammar on) or :8080 (grammar off)
```
 
---
 
## License
 
- **Code, scripts and the `llama.cpp` patch:** Apache-2.0.
- **Model weights:** derived from `Qwen/Qwen3-0.6B` (Apache-2.0) and trained on data including `Salesforce/xlam-function-calling-60k` (CC BY-NC 4.0). Published weights are released under **CC BY-NC 4.0** (non-commercial).
