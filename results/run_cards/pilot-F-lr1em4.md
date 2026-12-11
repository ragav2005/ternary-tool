# Run Card: `pilot-F-lr1em4`

- **Timestamp (UTC):** 2026-12-06T10:59:54.241633+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `F` (distill)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `0.2723 h` (`$0.19` / `₹18.17`)
- **Seed / LR / Tau:** `seed=42`, `lr=0.0001`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.5`
- **Throughput & VRAM:** `1438.6 tok/s`, peak VRAM `19.17 GB`
- **Checkpoint:** `checkpoints/pilot-F-lr1em4/best_hf` (best step `32`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 0.6887004953142283,
  "dev_ast_acc": 0.0,
  "dev_malformed_rate": 0.973630831643002,
  "dev_first_tok_notool_acc": 0.0,
  "dev_first_tok_tool_acc": 0.9875,
  "dev_false_refusal_rate": 0.012499999999999956,
  "dev_acc/hermes": 0.0,
  "dev_acc/xlam_60k": 0.0,
  "dev_acc/xlam_irrelevance": 0.0
}
```
