# Frozen deployment models

- `distill/ds_w0125_window2/`: final compact encoder, exact five-frame INT8 TFLite,
  output quantization metadata, float checkpoint and training provenance.
- `controllers/v1_2000/best.pt`: original V1 DDQN comparator.
- `controllers/v1_3/{2026,2027,2028}/best_constrained.pt`: frozen Round-1 full-training
  epoch-1 checkpoints; **seed 2026** remains the primary deployed controller.
- `controllers/comparators/`: exact V5/V6 weights/scalers required by the unchanged
  shared evaluator and its frozen protocol. They are preserved comparisons, not
  active development variants.
- `external/` (ignored): exact official DCASE checkpoint and clean pinned upstream
  source. Follow the [official model setup](../README.md#2-install-the-frozen-model-and-fixture-assets).

All model bytes and embedded configurations are unchanged. See `configs/layout.json`
for canonical-to-historical paths and SHA-256 identities. No training or re-export
occurred during reorganization. Root `requirements.txt` records the tested Python
packages. The original experimental conclusions are retained under `docs/reports/`.

The other width variants under `distill/` reproduce earlier encoder comparisons.
The [distillation report](../docs/distillation_refine.md) identifies the model
and normalization settings for each experiment.
