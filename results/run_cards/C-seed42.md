# Run Card: `C-seed42`

- **Timestamp (UTC):** 2026-12-09T19:11:11.449666+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `C` (distill)
- **GPU:** `NVIDIA L4` (`$0.39/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `2.4258 h` (`$0.95` / `₹89.27`)
- **Seed / LR / Tau:** `seed=42`, `lr=2e-05`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.5`
- **Throughput & VRAM:** `2428.4 tok/s`, peak VRAM `19.15 GB`
- **Checkpoint:** `checkpoints/C-seed42/best_hf` (best step `1500`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 0.05826645456913754,
  "dev_ast_acc": 0.8154158215010142,
  "dev_malformed_rate": 0.018255578093306288,
  "dev_first_tok_notool_acc": 0.989247311827957,
  "dev_first_tok_tool_acc": 1.0,
  "dev_false_refusal_rate": 0.0,
  "dev_acc/hermes": 0.76,
  "dev_acc/xlam_60k": 0.78,
  "dev_acc/xlam_irrelevance": 0.989247311827957
}
```
