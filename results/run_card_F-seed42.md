# Run Card: F-seed42

- **Variant:** F
- **GPU:** NVIDIA L4 (`l4-spot`, `asia-south1-b`)
- **Seed:** 42
- **Epochs / Max Seq Len:** 3.0 / 1344
- **LR / SubLN mult:** 5e-05 / 2.0
- **Loss weights (CE / KL / T):** 1.0 / 0.5 / 1.0
- **Tokens seen:** 14,268,574 (1532.6 tok/s)
- **Peak VRAM:** 19.17 GB
- **Runtime & Cost:** 1.178 hr (final resumed segment only; ~3.7–4.1 hr cumulative across Spot preemptions, ~$1.45–$1.60 / ₹136–₹150)
- **Best step (dev-selected):** 1758
- **Best checkpoint:** `checkpoints/F-seed42/best_hf`
- **Best snapped:** `checkpoints/F-seed42/best_snapped`

## Final Dev Metrics (493 Held-Out Examples, Unconstrained)
- **dev_ast_acc:** 0.6795
- **dev_ce:** 0.1419
- **dev_malformed_rate:** 0.0304
- **dev_first_tok_tool_acc:** 0.9975
- **dev_first_tok_notool_acc:** 0.9462
- **dev_false_refusal_rate:** 0.0025
- **dev_acc/hermes:** 0.6300
- **dev_acc/xlam_60k:** 0.6133
- **dev_acc/xlam_irrelevance:** 0.9462
