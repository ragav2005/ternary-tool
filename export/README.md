# Qwen3 Ternary + SubLN Export (`llama.cpp`)

Patch and parity scripts for running 1.58-bit ternary `Qwen3` models with BitNet-style SubLN layers (`attn_sub_norm` before `o_proj` and `ffn_sub_norm` before `down_proj`) in `llama.cpp`.

## Pinned `llama.cpp` Revision

- **Commit:** `ef6bc6f36`
- **Patch file:** `export/qwen3-subln.patch`

```diff
diff --git a/gguf-py/gguf/constants.py b/gguf-py/gguf/constants.py
index 3f13b83..fdd24d9 100644
--- a/gguf-py/gguf/constants.py
+++ b/gguf-py/gguf/constants.py
@@ -3366,6 +3366,7 @@ MODEL_TENSORS: dict[MODEL_ARCH, list[MODEL_TENSOR]] = {
         MODEL_TENSOR.OUTPUT,
         MODEL_TENSOR.ROPE_FREQS,
         MODEL_TENSOR.ATTN_NORM,
+        MODEL_TENSOR.ATTN_SUB_NORM,
         MODEL_TENSOR.ATTN_QKV,
         MODEL_TENSOR.ATTN_Q,
         MODEL_TENSOR.ATTN_Q_NORM,
@@ -3374,6 +3375,7 @@ MODEL_TENSORS: dict[MODEL_ARCH, list[MODEL_TENSOR]] = {
         MODEL_TENSOR.ATTN_V,
         MODEL_TENSOR.ATTN_OUT,
         MODEL_TENSOR.FFN_NORM,
+        MODEL_TENSOR.FFN_SUB_NORM,
         MODEL_TENSOR.FFN_GATE,
         MODEL_TENSOR.FFN_DOWN,
         MODEL_TENSOR.FFN_UP,
diff --git a/gguf-py/gguf/tensor_mapping.py b/gguf-py/gguf/tensor_mapping.py
index 61e4e7d..95a3d89 100644
--- a/gguf-py/gguf/tensor_mapping.py
+++ b/gguf-py/gguf/tensor_mapping.py
@@ -1453,10 +1453,14 @@ class TensorNameMap:
 
         MODEL_TENSOR.ATTN_SUB_NORM: (
             "model.layers.{bid}.self_attn.inner_attn_ln",  # bitnet
+            "model.layers.{bid}.self_attn.attn_sub_norm",  # qwen3-bitdistill
+            "layers.{bid}.self_attn.attn_sub_norm",
         ),
 
         MODEL_TENSOR.FFN_SUB_NORM: (
             "model.layers.{bid}.mlp.ffn_layernorm",  # bitnet
+            "model.layers.{bid}.mlp.ffn_sub_norm",  # qwen3-bitdistill
+            "layers.{bid}.mlp.ffn_sub_norm",
         ),
 
         MODEL_TENSOR.DEC_ATTN_NORM: (
diff --git a/src/models/qwen3.cpp b/src/models/qwen3.cpp
index 7a60529..f28b901 100644
--- a/src/models/qwen3.cpp
+++ b/src/models/qwen3.cpp
@@ -40,10 +40,12 @@ void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {
         create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
         layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);
 
-        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
-        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
+        layer.attn_k_norm   = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,   "weight", i), {n_embd_head_k}, 0);
+        layer.attn_q_norm   = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,   "weight", i), {n_embd_head_k}, 0);
+        layer.attn_sub_norm = create_tensor(tn(LLM_TENSOR_ATTN_SUB_NORM, "weight", i), {n_embd_head_k * n_head}, TENSOR_NOT_REQUIRED);
 
-        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
+        layer.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
+        layer.ffn_sub_norm = create_tensor(tn(LLM_TENSOR_FFN_SUB_NORM, "weight", i), {n_ff},   TENSOR_NOT_REQUIRED);
         layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
         layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
         layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
@@ -113,9 +115,23 @@ ggml_tensor * llama_model_qwen3::graph::build_backbone() {
             cb(Kcur, "Kcur", il);
             cb(Vcur, "Vcur", il);
 
-            cur = build_attn(inp_attn,
-                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
-                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
+            if (model.layers[il].attn_sub_norm) {
+                cur = build_attn(inp_attn,
+                        NULL, NULL, NULL,
+                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
+                cur = build_norm(cur,
+                        model.layers[il].attn_sub_norm, NULL,
+                        LLM_NORM_RMS, il);
+                cb(cur, "attn_sub_norm", il);
+                cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
+                if (model.layers[il].wo_b) {
+                    cur = ggml_add(ctx0, cur, model.layers[il].wo_b);
+                }
+            } else {
+                cur = build_attn(inp_attn,
+                        model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
+                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
+            }
         }
         if (il == n_layer - 1 && inp_out_ids) {
             cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
@@ -130,13 +146,29 @@ ggml_tensor * llama_model_qwen3::graph::build_backbone() {
                 LLM_NORM_RMS, il);
         cb(cur, "ffn_norm", il);
 
-        cur = build_ffn(cur,
-                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
-                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
-                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
-                NULL,
-                LLM_FFN_SILU, LLM_FFN_PAR, il);
-        cb(cur, "ffn_out", il);
+        if (model.layers[il].ffn_sub_norm) {
+            cur = build_ffn(cur,
+                    model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
+                    model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
+                    NULL,                      NULL, NULL,
+                    NULL,
+                    LLM_FFN_SILU, LLM_FFN_PAR, il);
+            cb(cur, "ffn_sub_out", il);
+            cur = build_norm(cur,
+                    model.layers[il].ffn_sub_norm, NULL,
+                    LLM_NORM_RMS, il);
+            cb(cur, "ffn_sub_norm", il);
+            cur = build_lora_mm(model.layers[il].ffn_down, cur, model.layers[il].ffn_down_s);
+            cb(cur, "ffn_down", il);
+        } else {
+            cur = build_ffn(cur,
+                    model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
+                    model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
+                    model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
+                    NULL,
+                    LLM_FFN_SILU, LLM_FFN_PAR, il);
+            cb(cur, "ffn_out", il);
+        }
 
         cur = ggml_add(ctx0, cur, ffn_inp);
 
```

## Reproduction

```bash
# 1. Apply patch and build llama.cpp runtime tools
git -C llama.cpp apply "$PWD/export/qwen3-subln.patch"
cmake --build llama.cpp/build --target llama-server llama-quantize llama-completion -j"$(nproc)"

# 2. Build tiny ternary + SubLN checkpoint and PyTorch reference logits
python export/build_tiny_ternary_qwen3.py

# 3. Convert to F16 GGUF, quantize to TQ2_0, and verify logit parity
python llama.cpp/convert_hf_to_gguf.py export/tiny-qwen3-ternary-hf --outfile export/tiny-qwen3-ternary-f16.gguf --outtype f16
./llama.cpp/build/bin/llama-quantize export/tiny-qwen3-ternary-f16.gguf export/tiny-qwen3-ternary-tq2_0.gguf TQ2_0
python export/compare_parity.py export/pytorch_ref_logits.pt _ --write-ids export/ids.txt
./export/dump_logits export/tiny-qwen3-ternary-tq2_0.gguf export/ids.txt export/tq2_logits.bin
python export/compare_parity.py export/pytorch_ref_logits.pt export/tq2_logits.bin
```
