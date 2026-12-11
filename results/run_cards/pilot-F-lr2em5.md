# Run Card: `pilot-F-lr2em5`

- **Timestamp (UTC):** 2026-12-06T09:46:52.197837+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `F` (distill)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `0.5599 h` (`$0.40` / `₹37.37`)
- **Seed / LR / Tau:** `seed=42`, `lr=2e-05`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.5`
- **Throughput & VRAM:** `1050.7 tok/s`, peak VRAM `14.66 GB`
- **Checkpoint:** `checkpoints/pilot-F-lr2em5/best_hf` (best step `16`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 1.1328930558714514,
  "dev_ast_acc": 0.18255578093306288,
  "dev_malformed_rate": 0.014198782961460446,
  "dev_first_tok_notool_acc": 1.0,
  "dev_first_tok_tool_acc": 0.0,
  "dev_false_refusal_rate": 1.0,
  "dev_acc/hermes": 0.0,
  "dev_acc/xlam_60k": 0.0,
  "dev_acc/xlam_irrelevance": 0.967741935483871
}
```
