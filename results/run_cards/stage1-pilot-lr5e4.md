# Run Card: `stage1-pilot-lr5e4`

- **Timestamp (UTC):** 2026-11-29T12:11:41.015038+00:00
- **Git Commit:** `90ba3cc`
- **Variant / Stage:** `STAGE1_WARMUP` (warmup)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `2.3066 h` (`$1.64` / `₹153.94`)
- **Seed / LR / Tau:** `seed=42`, `lr=0.0005`, `tau=N/A`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.0`
- **Throughput & VRAM:** `2735.0 tok/s`, peak VRAM `18.43 GB`
- **Checkpoint:** `checkpoints/stage1-pilot-lr5e4/best_hf` (best step `611`)

## Metrics
```json
{
  "final_train_loss": 2.6798025369644165,
  "best_val_ppl": 57.331067065264094,
  "fp16_base_val_ppl": 21.642438499674412,
  "max_second_half_spike": 0.004312755120917888,
  "projected_hours": {
    "warmup_500M": 50.78,
    "warmup_250M": 25.39,
    "distill_15M": 1.52
  }
}
```
