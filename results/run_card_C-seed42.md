# Run Card: C-seed42

- **Variant:** C
- **GPU:** NVIDIA L4 (`l4-spot`, `asia-south1-b`)
- **Seed:** 42
- **Epochs / Max Seq Len:** 3.0 / 1344
- **LR / SubLN mult:** 2e-05 / 1.0
- **Loss weights (CE / KL / T):** 1.0 / 0.5 / 1.0
- **Tokens seen:** 14,268,574 (2428.4 tok/s)
- **Peak VRAM:** 19.15 GB
- **Runtime & Cost:** 2.426 hr ($0.95 / ₹89.27 at $0.3915/hr)
- **Best step (dev-selected):** 1500
- **Best checkpoint:** `checkpoints/C-seed42/best_hf`
- **Best snapped:** `N/A (dense 16-bit)`

## Final Dev Metrics (493 Held-Out Examples, Unconstrained)
- **dev_ast_acc:** 0.8154
- **dev_ce:** 0.0583
- **dev_malformed_rate:** 0.0183
- **dev_first_tok_tool_acc:** 1.0000
- **dev_first_tok_notool_acc:** 0.9892
- **dev_false_refusal_rate:** 0.0000
- **dev_acc/hermes:** 0.7600
- **dev_acc/xlam_60k:** 0.7800
- **dev_acc/xlam_irrelevance:** 0.9892
