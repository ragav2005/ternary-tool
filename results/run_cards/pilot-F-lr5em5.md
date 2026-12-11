# Run Card: `pilot-F-lr5em5`

- **Timestamp (UTC):** 2026-12-06T10:43:02.555090+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `F` (distill)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `0.2719 h` (`$0.19` / `₹18.14`)
- **Seed / LR / Tau:** `seed=42`, `lr=5e-05`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.5`
- **Throughput & VRAM:** `1426.3 tok/s`, peak VRAM `19.17 GB`
- **Checkpoint:** `checkpoints/pilot-F-lr5em5/best_hf` (best step `32`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 0.8979781967806508,
  "dev_ast_acc": 0.014198782961460446,
  "dev_malformed_rate": 0.9066937119675457,
  "dev_first_tok_notool_acc": 1.0,
  "dev_first_tok_tool_acc": 0.0,
  "dev_false_refusal_rate": 1.0,
  "dev_acc/hermes": 0.0,
  "dev_acc/xlam_60k": 0.0,
  "dev_acc/xlam_irrelevance": 0.07526881720430108
}
```
