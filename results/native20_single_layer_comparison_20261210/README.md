# Native-20ms single-layer comparison

This directory contains only the fixed native-20ms PartialSpoof protocol established on 2026-11-23.

- Six groups: WavLM Layer 6, 9 and 12, each with `cnn_bigru` and `cnn_bigru_adapter_boundary`.
- Seeds: 666, 667 and 668 for every group (18 runs total).
- TRAIN 6,345 / DEV 2,484 / EVAL 3,562; fixed UID lists.
- DEV selects the threshold under real-duration FPR <= 5% and the checkpoint by Event-F1@IoU0.5. EVAL does not retune either.
- Thresholds are raw logits, not probabilities.
- `single_layer_runs.csv` contains every seed; `single_layer_summary.csv` contains mean and sample SD over three seeds.
- `metrics/` preserves the complete per-run native-20ms metric JSON.

The two backends differ in training budget/augmentation as well as adapter+boundary. Do not describe their difference as a module-only causal ablation.

No 160 ms labels, legacy metrics, or pre-2026-11-23 results are included in this directory.
