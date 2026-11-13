## Teacher Model & Chat Template Alignment (`Qwen3-4B-Instruct-2507` -> `Qwen3-0.6B`)

- **Teacher choice:** Went with `Qwen/Qwen3-4B-Instruct-2507` instead of the base `Qwen3-4B` since it handles non-thinking tool calls cleanly and hit 92.52% macro AST accuracy on BFCL (with GBNF enabled).
- **Phase 3 logit caching note:** `Qwen3-4B-Instruct-2507` and `Qwen3-0.6B` use different chat templates (`Qwen3-0.6B` expects the `<think>\n\n</think>\n\n` prefix for non-thinking mode, while `4B-Instruct-2507` doesn't). When caching teacher logits in Phase 3, format and tokenize all prompts using the **student (`Qwen3-0.6B`) template** first, then pass those exact `input_ids` into the teacher. Their vocabularies are identical, so this keeps token positions aligned 1-to-1 for the KL loss.

## Phase 1 Export & `llama.cpp` SubLN Patch
- **Pinned `llama.cpp` commit:** `ef6bc6f36`
- **Patch:** `export/qwen3-subln.patch` registers optional `blk.{bid}.attn_sub_norm` (`{n_embd_head_k * n_head}`) and `blk.{bid}.ffn_sub_norm` (`{n_ff}`) tensors for `LLM_ARCH_QWEN3` and runs RMSNorm right before `wo` and `ffn_down` when present.
- **Verification:** On the 2-layer tiny Qwen3 checkpoint (151,936 vocab), `TQ2_0` hits `0.99872` worst cosine similarity (`0.3965` worst max logit diff) against PyTorch and passes `test-gbnf-validator` under `llama-completion`.

## Phase 2 Week 4: `BitLinear` & `SubLN` Notes
- **Activation scale granularity:** Training uses per-token 8-bit `absmax` scaling while `llama.cpp` `TQ2_0` kernels quantize activations per 256-value block. Keeping per-token for now; if Phase 5 parity degrades noticeably, switch `absmax_quantize_activations` to 256-element blocks.
- **BF16 autocast rounding:** Under BF16 autocast, quantized activations are cast to BF16 (~0.4% relative rounding error), which is acceptable for QAT while shadow weights remain in FP32.

## Phase 2 Week 5: Gate Pass & Parity Baseline
- **Gate status:** Passed. PyTorch FP32, `llama.cpp` `F16` GGUF, and `llama.cpp` `TQ2_0` (`+ Q6_K` embeddings) all achieved **98/100** exact greedy sequence matches with identical failures (`best_avg_loss=0.002481` at step 290, `min_loss=0.000123`, final `ternary_flip_rate=1.58e-05`), confirming zero drift across `HF -> F16 -> TQ2_0` export and `SubLN` inference.
- **Root cause of 2 misses:** Confirmed zero duplicate prompts (`[]`); the 2 misses are thin logit margins from the 300-step overfit budget, identical across FP32, F16, and TQ2_0.
- **Schedule carried into Phase 4:** Gradient clipping (`max_norm=1.0` after `scaler.unscale_`), cosine LR decay all the way to `0.0`, and exporting the lowest trailing-loss checkpoint rather than the final step.
- **Tesla T4 hardware baseline (for Phase 4 GPU budgeting):** `752.1 tokens/sec` at `11.87 GB` peak VRAM (`FP16 + GradScaler`, `seq_len=384`, `batch_tokens_per_step=8`), projecting `11.08 hrs` per 30M-token distillation run (`184.66 hrs` per 0.5B-token warm-up) on a T4.

## Phase 3 Week 6: Training Dataset & BFCL Dedupe (`week6_v1`)
- **Sources & sampling (`seed=42`, `Qwen/Qwen3-0.6B` fast tokenizer):** `6,000` `Salesforce/xlam-function-calling-60k` + `2,000` `MadeAgents/xlam-irrelevance-7.5k` + `2,000` `NousResearch/hermes-function-calling-v1` (`func_calling_singleturn` + `glaive_func_calling`) = **10,000** rows (`4,969,529` total tokens, `435,847` supervised assistant tokens).
- **Filtering & dedupe counts removed:**
  - Conversion malformed rows skipped: `0` xLAM-60k, `600` xLAM-irrelevance (empty query/tools), `789` Hermes (upstream `ExpertQAExtractor` rows with `"name"` misplaced inside `"arguments"`).
  - BFCL overlap (`5,251` items checked): `2` exact normalized query matches, `18` general near-duplicates (TF-IDF cosine $\ge 0.90$), `16` shared-function near-duplicates ($\ge 0.75$). Automated `data.verify_no_bfcl` gate passed with `0` remaining overlaps.
  - Intra-train exact rendered-prompt duplicates removed: `16` (`0` render errors).
  - Length filtering (no truncation): `p50=439`, `p90=840`, `p95=986`, `p99=1245`, `max=2493` → dropped `125` rows above `max_seq_len=1245`.
- **Supervision structure:** `7,593` tool-call rows (`29.5%` average assistant tokens weighted `2.0` on function names and argument values via rendered-JSON character offsets) and `2,407` no-tool/refusal rows (`242` unique refusal responses).

## Phase 3 Week 6: Training Dataset & BFCL Dedupe (`week6_v1`)
- **Sources & sampling (`seed=42`, `Qwen/Qwen3-0.6B` fast tokenizer):** `6,000` `Salesforce/xlam-function-calling-60k` (`3,150` parallel) + `2,000` `MadeAgents/xlam-irrelevance-7.5k` + `2,000` `NousResearch/hermes-function-calling-v1` (`func_calling_singleturn` + `glaive_func_calling`, `311` parallel) = **10,000** rows (`5,076,973` total tokens, `450,277` supervised assistant tokens).
- **Filtering & dedupe counts removed:**
  - Conversion & strict schema validation skipped: `43` xLAM-60k, `701` xLAM-irrelevance, `1,941` Hermes (upstream malformed/no-tool/schema-violating rows).
  - BFCL overlap (`5,251` items checked): `3` exact normalized query matches, `22` general near-duplicates (TF-IDF cosine >= 0.90), `25` shared-function near-duplicates (>= 0.75). Automated `data.verify_no_bfcl` gate passed with `0` remaining overlaps.
  - Intra-train exact and normalized `(query + sorted tool names)` duplicates removed: `450` (`0` render errors).
  - Length filtering (dropped, no truncation): `p50=456`, `p90=862`, `p95=1013`, `p99=1284`, `max=2493` -> dropped `144` rows above `max_seq_len=1284`.
- **Integrity audit (`data.audit_dataset`):** `PASS` — zero BPE boundary splits, zero undeclared tools or arg keys, zero missing required arguments, zero non-standard JSON Schema types, zero span-weight defects, and zero intra-train prompt collisions.
