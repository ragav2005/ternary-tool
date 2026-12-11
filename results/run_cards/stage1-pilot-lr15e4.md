# Run Card: `stage1-pilot-lr15e4`

- **Timestamp (UTC):** 2026-11-28T20:06:36.068563+00:00
- **Git Commit:** `90ba3cc`
- **Variant / Stage:** `STAGE1_WARMUP` (warmup)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `3.6890 h` (`$2.62` / `₹246.20`)
- **Seed / LR / Tau:** `seed=42`, `lr=0.00015`, `tau=N/A`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.0`
- **Throughput & VRAM:** `1689.4 tok/s`, peak VRAM `16.41 GB`
- **Checkpoint:** `checkpoints/stage1-pilot-lr15e4/best_hf` (best step `611`)

## Metrics
```json
{
  "final_train_loss": 2.3753095865249634,
  "best_val_ppl": 44.243695529978474,
  "fp16_base_val_ppl": 21.63792461007829,
  "max_second_half_spike": 0.03904935240745511,
  "projected_hours": {
    "warmup_500M": 82.21,
    "warmup_250M": 41.11,
    "distill_15M": 2.47
  }
}
```
