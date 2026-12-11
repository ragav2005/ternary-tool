# Run Card: `E-seed42`

- **Timestamp (UTC):** 2026-12-09T16:45:16.342330+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `E` (distill)
- **GPU:** `NVIDIA L4` (`$0.39/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `3.6270 h` (`$1.42` / `₹133.48`)
- **Seed / LR / Tau:** `seed=42`, `lr=5e-05`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.0`
- **Throughput & VRAM:** `1548.1 tok/s`, peak VRAM `19.17 GB`
- **Checkpoint:** `checkpoints/E-seed42/best_hf` (best step `1758`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 0.1429825788193299,
  "dev_ast_acc": 0.691683569979716,
  "dev_malformed_rate": 0.02231237322515213,
  "dev_first_tok_notool_acc": 0.978494623655914,
  "dev_first_tok_tool_acc": 0.9925,
  "dev_false_refusal_rate": 0.007499999999999951,
  "dev_acc/hermes": 0.65,
  "dev_acc/xlam_60k": 0.6166666666666667,
  "dev_acc/xlam_irrelevance": 0.978494623655914
}
```
