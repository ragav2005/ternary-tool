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

## Phase 3 (Weeks 6 & 7) Closeout
- **Distillation dataset (`week6_v1`):** 10,000 rows (`6,000` xLAM-60k, `2,000` xLAM-irrelevance, `2,000` Hermes), `450,277` target assistant tokens, `0` BFCL overlap across 5,251 benchmark items.
- **Warm-up corpus (`warmup_0.5b`):** `499,998,720` tokens across `20` `uint32` shards (`244,140 x 2048`, `<|endoftext|>` ID `151643`), actual mix `69.3%` English / `28.3%` code / `2.5%` JSON-structured; versioned on Hugging Face.
- **Whiteboard eval (`eval/whiteboard_test.jsonl`):** `160` hand-authored cases (`40` simple, `45` multiple, `40` parallel, `35` no-tool), 20-case review completed (`eval/review_20.md`).
- **Teacher logit cache (`week7_teacher_cache`):** `Qwen/Qwen3-4B` (`fp16`, full-vocab `log_softmax` top-32, `max_top32_prob_mass=1.0009`), agreement overall `0.9582` / tool-span `0.9813` (`hermes`: `0.9887`, `xlam_60k`: `0.9788`); archived locally and in `ragavvignes/ternary-tool-week6-distill`.
## Phase 3 (Weeks 6 & 7) Closeout

### 1. Training Dataset (`data/processed/week6_v1/train.jsonl`)
- **Final split & token totals:** `10,000` rows (`6,000` `xlam_60k`, `2,000` `xlam_irrelevance`, `2,000` `hermes`), `5,076,973` total tokens, `450,277` assistant target tokens (`seed=42`).
- **Deduplication:** Checked against `5,251` BFCL benchmark items and removed `50` overlapping rows (`3` exact query matches, `22` near-general, `25` near-shared-function) plus `450` intra-train prompt duplicates.
- **Conversion skips (`2,685` total):**
  - `xlam_60k` (`43`): all `43` failed schema validation due to missing required arguments in source gold calls.
  - `xlam_irrelevance` (`701`): all `701` had empty query or empty tools fields.
  - `hermes` (`1,941`): `747` had no `<tool_call>` block (plain chat turns), `637` lacked `<tools>...</tools>` in the system prompt, and `557` had malformed/non-call JSON payloads.
- **Max sequence length (`max_seq_len = 1284`, padded to `1344` in Phase 4):** Pre-filter 99th percentile (`p50=456`, `p90=862`, `p95=1013`, `p99=1284`, `max=2493`) dropped `144` rows over `1,284` tokens (`by_source={'xlam_60k': 88, 'xlam_irrelevance': 9, 'hermes': 47}`, `by_call_type={'parallel_call': 70, 'single_call': 65, 'no_tool': 9}`, `by_tool_count={'2-4_tools': 78, '5+_tools': 62, '1_tool': 4}`, mean tools `dropped=5.02` vs `kept=2.60`, mean calls `dropped=1.99` vs `kept=1.25`). Post-filter train max is `1,284` (`p50=450`, `p95=975`, `p99=1163`); Phase 4 pads batches to `1344` (nearest multiple of `64` above `1284`) for tensor-core efficiency.

### 2. Teacher Selection & Irrelevance Loss Rule (`week7_teacher_cache`)
- **Teacher model (`Qwen/Qwen3-4B`, `enable_thinking=False`):** Selected over `Qwen3-4B-Instruct-2507` so teacher and `Qwen/Qwen3-0.6B` student share the exact vocabulary (`151,936`) and chat template (including empty `<think></think>` scaffolding). Full-vocab `fp16` top-32 cache (`450,277 x 32`, `max_top32_prob_mass=1.0009`) achieved `0.9582` overall top-1 agreement (`0.9813` on weight-2 tool spans: `hermes` `0.9887`, `xlam_60k` `0.9788`) and is versioned locally and in `ragavvignes/ternary-tool-week6-distill`.
- **Irrelevance loss & filtering decision:** Irrelevance rows use CE-only (`kl_weight=0`); teacher top-1 `<tool_call>` on `7.25%` (`145/2000`) and mean `P=0.072` at the first token. Manual audit of 10 of those 145 rows confirmed 6/10 had valid or partial distractor tools (`xlamirrel_6637`, `2425`, `6032`, `6295`, `4274`, `5136`), so Phase 4 drops those `145` flagged rows in the dataloader (retaining `1,855` clean irrelevance rows, `18.8%` of `9,855`), applies CE-only (`kl_weight=0`) with equal `β` to tool rows (`α·KL + β·CE`), and logs first-token no-tool accuracy on the `35` whiteboard `no-tool` cases at every eval step.

### 3. Warm-Up Corpus & Whiteboard Evaluation
- **Warm-up shards (`warmup_0.5b`):** `499,998,720` tokens across `20` `uint32` shards (`244,140 x 2048`, `<|endoftext|>` ID `151643`), actual mix `69.3%` English / `28.3%` code / `2.5%` JSON-structured; uploaded to private Hugging Face dataset repo.
- **Whiteboard eval (`eval/whiteboard_test.jsonl`):** `160` hand-written cases (`40` simple, `45` multiple, `40` parallel, `35` no-tool) validated leak-free (`eval/validate_whiteboard.py`). Initial 20-case check saved in `eval/review_20.md`; send a blank copy to a classmate for an independent check before reporting final Phase 4 eval scores.

- **Loss normalization & temperature details (`train/loss.py`):**
  - Span-weighted CE divides by `num_ce_tokens` (`sum(w * ce) / n_ce`), so weight-2 tool-span tokens carry exact `2.0x` gradient weight relative to weight-1 tokens (with batch CE scale varying slightly with span fraction).
  - At `tau = 1.0`, KL uses exact 33-bucket divergence (top-32 rescaled to `<= 1.0` + exact non-top-32 `logsumexp` student tail); at `tau > 1.0`, KL uses support-matched renormalization over the top-32 IDs scaled by `tau**2` (logged as an approximation since teacher tail mass at `tau > 1` is not stored in a `tau = 1` cache).

- **Gradient accumulation & pooled bucketing (`train/distill_data.py`):**
  - `LengthBucketBatchSampler` uses pooled length bucketing (`pool_batches = 50`, calling `sampler.set_epoch(epoch)` each epoch) so padding stays low without locking identical batches or isolating short `xlam_irrelevance` rows from longer `hermes` rows across epochs.
  - Gradient accumulation weights each micro-batch by its supervised token count (`num_ce_tokens` / `num_kl_tokens`) rather than taking an unweighted average of micro-batch means, preventing short micro-batches from dominating gradient updates.

- **Dev evaluation & checkpoint selection (`train/dev_eval.py`):**
  - Checkpoints are selected strictly by unconstrained greedy **`dev_ast_acc`** (never BFCL). `ToolSchemaLogitsProcessor` is logged only as a secondary diagnostic (`dev_ast_acc_grammar` + `dev_grammar_fallbacks`); final grammar-constrained benchmark numbers come from `llama.cpp` with full GBNF in Phase 5.
  - `dev_ce` is computed as plain unweighted token CE (`target_weights=None`) via hidden-state slicing (`model.model` + `model.lm_head` on supervised positions) to avoid full-vocab logit memory spikes.
  - Both directional first-token metrics are logged on dev: `dev_first_tok_notool_acc` (irrelevance rows avoiding `<tool_call>`) and `dev_false_refusal_rate` (tool rows failing to emit `<tool_call>` first).

## Stage 1 Warm-Up LR Pilot Decision

- **Hardware:** 1× NVIDIA L4 (`g2-standard-4`, `us-central1-c`, `$0.71/hr`)
- **Base / Commit:** `Qwen3-0.6B` (ternary + SubLN, `subln_lr_mult=2.0`), git commit `90ba3cc`
- **FP16 Baseline Val PPL:** `21.64`
- **Pilot Budget:** `20M` tokens (`611` steps, effective batch `32,768` tokens/step), seed `42`, total pilot cost `$5.89` (`₹553.49`)

| Peak LR | Config | Throughput | Peak VRAM | 10M Val PPL | 20M Val PPL | Max 2nd-Half Spike | 2nd-Half 50-Step Mean Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1.5e-4` | `bs=4, ga=4`, grad ckpt ON | `1,689 tok/s` | `16.41 GB` | `57.58` | **`44.24`** | `0.039` | `3.283 → 3.210 → 3.122 → 3.123 → 3.039 → 3.002 → 2.918` |
| `3e-4` | `bs=1, ga=16`, `--no-grad-checkpointing` | `2,767 tok/s` | `18.43 GB` | `62.47` | `44.89` | `0.021` | `3.373 → 3.278 → 3.170 → 3.155 → 3.062 → 3.019 → 2.931` |
| `5e-4` | `bs=1, ga=16`, `--no-grad-checkpointing` | `2,735 tok/s` | `18.43 GB` | `89.20` | `57.33` | `0.004` | `3.765 → 3.623 → 3.468 → 3.434 → 3.327 → 3.279 → 3.184` |

- **Selected Peak LR:** `1.5e-4`. Won at both `10M` and `20M` validation checkpoints and led in every 50-step window of the second half. `5e-4` degraded perplexity by ~30% and was eliminated.
- **Throughput Note:** All three runs ran solo on the L4. The `1,689` vs `~2,750 tok/s` difference came solely from disabling gradient checkpointing (`bs=1, ga=16, --no-grad-checkpointing`) on `3e-4` and `5e-4`. Throughput optimization will be benchmarked before launching the full `500M` warm-up.
- **Caveat (Lower Grid Edge):** `1.5e-4` is the lowest learning rate tested; `5e-5` from the original plan was not run because the `1.5e-4`–`3e-4` region is already flat (`1.5%` gap), cosine decay naturally spends the second half below `7.5e-5`, and overly small step sizes can stall early ternary flips on a `500M`-token horizon.


## Stage 1 Full Warm-Up (`stage1-warmup-500m-lr15e4`)
- **Result:** Completed `500.01M` tokens (`step 15,259`, `lr=1.5e-4`, `seed=42`, git commit `2435ba9`) on NVIDIA L4 (`asia-south1-b`), hitting `best_val_ppl = 22.23` vs FP16 Qwen3-0.6B `21.64` (`+0.58` PPL / `+2.7%`), `final_train_loss = 2.3091`, and `flip = 0.00000`.
- **Selected checkpoint:** `best_hf` (`step 15,259`) as the Stage 3 distillation initialization checkpoint for Runs F and E.
