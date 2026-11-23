# REBR lightweight pilot

REBR is a frozen-detector event-boundary residual regressor. It does not change
the detector, its logits, its threshold, or the final native-20ms evaluation
rules.

## Fixed detectors

The completed pilot uses seed 666:

```text
A: results/full_ab/A_666/best.pt
B: results/full_ab/B_666/best.pt
```

Each detector is fully frozen in evaluation mode. The fixed DEV thresholds are
read from `results/full_ab/frozen_dev.json`. They are not recalibrated for R1
or R2.

## Data isolation

- REBR train UIDs: 800 recordings from `data/pilot_v1`.
- REBR DEV UIDs: 200 recordings from `data/pilot_v1`.
- These train recordings were already seen when the A/B detectors were trained,
  so the REBR training source is explicitly **non-OOF**.
- EVAL is not used.
- No 160ms label participates in REBR training or evaluation.

## Required inputs

- `results/full_ab/{A_666,B_666}/best.pt`
- `results/full_ab/frozen_dev.json`
- `data/pilot_v1/sample_audit.json` and manifests
- full train/dev reference and WavLM-layer feature caches

The large caches are not committed to Git.

## Run

```bash
cd /root/autodl-tmp/ps20_four_resolution_20261123
export PYTHONPATH="$PWD:$PWD/experiments/wavlm_ablation_ab_20261119/code"
bash scripts/rebr_pilot.sh
```

The command first runs synthetic semantic checks, exports frozen detector
features for the 800/200 UID sets, trains R0/R1/R2 for A and B, evaluates DEV,
and writes `results/rebr_pilot/REBR_REPORT.md`.

## Correction

REBR predicts two signed errors in units of 20ms. It trains only on candidates
matched to truth at IoU >= 0.5 with maximum-cardinality one-to-one matching.
Targets are never absolute values and are not clipped during training.

At inference every candidate is corrected. Each endpoint is limited to 80ms,
clipped to the recording, snapped to a legal boundary, and validated. Invalid
or empty intervals fall back to the original candidate.

## Outputs

```text
results/rebr_pilot/A/
results/rebr_pilot/B/
results/rebr_pilot/REBR_REPORT.md
results/rebr_pilot/boundary_mae.png
```

Each detector directory contains its REBR checkpoint, feature-export metadata,
per-epoch history, all corrected DEV candidates, fixed matched-pair boundary
results and the R0/R1/R2 summary.
