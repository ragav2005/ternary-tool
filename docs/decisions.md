## Teacher Model & Chat Template Alignment (`Qwen3-4B-Instruct-2507` -> `Qwen3-0.6B`)

- **Teacher choice:** Went with `Qwen/Qwen3-4B-Instruct-2507` instead of the base `Qwen3-4B` since it handles non-thinking tool calls cleanly and hit 92.52% macro AST accuracy on BFCL (with GBNF enabled).
- **Phase 3 logit caching note:** `Qwen3-4B-Instruct-2507` and `Qwen3-0.6B` use different chat templates (`Qwen3-0.6B` expects the `<think>\n\n</think>\n\n` prefix for non-thinking mode, while `4B-Instruct-2507` doesn't). When caching teacher logits in Phase 3, format and tokenize all prompts using the **student (`Qwen3-0.6B`) template** first, then pass those exact `input_ids` into the teacher. Their vocabularies are identical, so this keeps token positions aligned 1-to-1 for the KL loss.

## Phase 1 Export & `llama.cpp` SubLN Patch
- **Pinned `llama.cpp` commit:** `ef6bc6f36`
- **Patch:** `export/qwen3-subln.patch` registers optional `blk.{bid}.attn_sub_norm` (`{n_embd_head_k * n_head}`) and `blk.{bid}.ffn_sub_norm` (`{n_ff}`) tensors for `LLM_ARCH_QWEN3` and runs RMSNorm right before `wo` and `ffn_down` when present.
- **Verification:** On the 2-layer tiny Qwen3 checkpoint (151,936 vocab), `TQ2_0` hits `0.99872` worst cosine similarity (`0.3965` worst max logit diff) against PyTorch and passes `test-gbnf-validator` under `llama-completion`.
