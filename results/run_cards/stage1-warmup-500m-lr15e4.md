# Run Card: `stage1-warmup-500m-lr15e4`

- **Timestamp (UTC):** 2026-12-04T12:44:01.700946+00:00
- **Git Commit:** `2435ba9`
- **Variant / Stage:** `STAGE1_WARMUP` (warmup)
- **GPU:** `NVIDIA L4` (`$0.71/hr`, `94 INR/USD`)
- **Wall-Clock Hours:** `0.0723 h` (`$0.05` / `₹4.83`)
- **Seed / LR / Tau:** `seed=42`, `lr=0.00015`, `tau=N/A`
- **Loss Weights:** `ce_weight=1.0`, `kl_weight=0.0`
- **Throughput & VRAM:** `0.0 tok/s`, peak VRAM `6.66 GB`
- **Checkpoint:** `/home/kavearhasi/ternary-tool/checkpoints/stage1-warmup-500m-lr15e4/best_hf` (best step `15259`)
- **Opt Flags:** `{"compile_backbone": true, "fast_loop": true, "frozen_quant_eval": true, "fused_adamw": true, "grad_checkpointing": false, "loss_backend": "torch", "prefetch": true}`

## Metrics
```json
{
  "final_train_loss": 2.3090507984161377,
  "best_val_ppl": 22.225077870992546,
  "fp16_base_val_ppl": 21.6410400290695,
  "max_second_half_spike": 0.5130017757415772,
  "projected_hours": {
    "warmup_500M": Infinity,
    "warmup_250M": Infinity,
    "distill_15M": Infinity
  }
}
```
