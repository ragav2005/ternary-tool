# Run Card: `F-seed42`

- **Timestamp (UTC):** 2026-12-09T13:07:03.951620+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `F` (distill)
- **GPU:** `NVIDIA L4` (`$0.39/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `1.1783 h` (`$0.46` / `₹43.36`)
- **Seed / LR / Tau:** `seed=42`, `lr=5e-05`, `tau=1.0`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.5`
- **Throughput & VRAM:** `1532.6 tok/s`, peak VRAM `19.17 GB`
- **Checkpoint:** `checkpoints/F-seed42/best_hf` (best step `1758`)
- **Opt Flags:** `{"compile_backbone": false, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": true, "masked_lm_head": true, "num_workers": 2}`

## Metrics
```json
{
  "dev_ce": 0.14187840048548486,
  "dev_ast_acc": 0.6795131845841785,
  "dev_malformed_rate": 0.030425963488843813,
  "dev_first_tok_notool_acc": 0.946236559139785,
  "dev_first_tok_tool_acc": 0.9975,
  "dev_false_refusal_rate": 0.0024999999999999467,
  "dev_acc/hermes": 0.63,
  "dev_acc/xlam_60k": 0.6133333333333333,
  "dev_acc/xlam_irrelevance": 0.946236559139785
}
```
