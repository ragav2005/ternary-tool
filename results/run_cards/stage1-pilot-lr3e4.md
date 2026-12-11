# Run Card: `stage1-pilot-lr3e4`

- **Timestamp (UTC):** 2026-11-29T05:53:25.511241+00:00
- **Git Commit:** `90ba3cc`
- **Variant / Stage:** `STAGE1_WARMUP` (warmup)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `2.2978 h` (`$1.63` / `₹153.35`)
- **Seed / LR / Tau:** `seed=42`, `lr=0.0003`, `tau=N/A`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.0`
- **Throughput & VRAM:** `2767.2 tok/s`, peak VRAM `18.43 GB`
- **Checkpoint:** `checkpoints/stage1-pilot-lr3e4/best_hf` (best step `611`)

## Metrics
```json
{
  "final_train_loss": 2.390232540667057,
  "best_val_ppl": 44.887576121447744,
  "fp16_base_val_ppl": 21.642438499674412,
  "max_second_half_spike": 0.020523043256253093,
  "projected_hours": {
    "warmup_500M": 50.19,
    "warmup_250M": 25.1,
    "distill_15M": 1.51
  }
}
```
