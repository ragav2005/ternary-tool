# Run Card: E-seed42

- **Variant:** E
- **GPU:** NVIDIA L4 (`l4-spot`, `asia-south1-b`)
- **Seed:** 42
- **Epochs / Max Seq Len:** 3.0 / 1344
- **LR / SubLN mult:** 5e-05 / 2.0
- **Loss weights (CE / KL / T):** 1.0 / 0.0 / 1.0
- **Tokens seen:** 14,268,574 (1548.1 tok/s)
- **Peak VRAM:** 19.17 GB
- **Runtime & Cost:** 3.627 hr ($1.42 / ₹133.48 at $0.3915/hr)
- **Best step (dev-selected):** 1758
- **Best checkpoint:** `checkpoints/E-seed42/best_hf`
- **Best snapped:** `checkpoints/E-seed42/best_snapped`

## Final Dev Metrics (493 Held-Out Examples, Unconstrained)
- **dev_ast_acc:** 0.6917
- **dev_ce:** 0.1430
- **dev_malformed_rate:** 0.0223
- **dev_first_tok_tool_acc:** 0.9925
- **dev_first_tok_notool_acc:** 0.9785
- **dev_false_refusal_rate:** 0.0075
- **dev_acc/hermes:** 0.6500
- **dev_acc/xlam_60k:** 0.6167
- **dev_acc/xlam_irrelevance:** 0.9785
