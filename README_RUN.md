# PS20 four-resolution experiment

This tree implements the native-20ms PS experiment protocol. It does not use
LPS, `train_review`, legacy 160ms supervision, or historical checkpoints.

## Data identity

- TRAIN: `train_detector + train_edit = 6,345`
- DEV: `2,484`
- EVAL: `3,562`
- Official NPY direction: `1=real, 0=fake`
- Internal training/evaluation direction: `1=fake, 0=real`
- 160ms auxiliary labels: derived from the same 20ms labels with
  `any(fake)` over each storage window
- SALF: current G2 per-20ms WavLM layer fusion from `salf/model.py`
- Frozen WavLM: Base Plus, revision
  `4c66d4806a428f2e922ccfa1a962776e232d487b`

## Ordered run

```bash
export ROOT="$PWD"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
export PYTHON=/root/miniconda3/bin/python

"$PYTHON" -m ps20.selftest
bash scripts/build_data_and_cache.sh
python -m ps20.train --arm E0 --seed 666 \
  --config configs/experiments.json --cache cache --output runs \
  --device cuda --threads 4
bash scripts/train_all.sh
bash scripts/finalize_eval.sh
```

`train_all.sh` skips runs that already have a verified `complete.json`.
`finalize_eval.sh` first executes `ps20.freeze`; it will refuse to continue
unless all 15 training runs are complete and every checkpoint, threshold,
protocol and history hash agrees. Only after that does it build the EVAL cache.

## Main outputs

```text
runs/E0_666/                  # model-specific config, per-epoch history,
                              # epoch checkpoints, best.pt, complete.json
runs/frozen.json              # all DEV selections and thresholds
runs/E3_666/scale_weights.npz # valid per-20ms 40/80/160 weight locations
runs/E3_666/dynamic_scale_weights.png
runs/results_per_seed.csv
runs/results.csv
runs/FINAL_REPORT.md
reports/PHASE1_DATA_AUDIT.md
```

## Cache safety

Each reference cache records the 20ms label hash and the derived 160ms label
hash. Training rejects caches whose labels were not derived from the pinned
20ms source. EVAL cache generation requires `runs/frozen.json`.

The train WavLM three-layer cache is approximately 31GB. On the target server
it should be stored under `/dev/shm`; DEV and EVAL caches remain on disk.

## Pilot A/B (completed)

The requested lightweight pilot is implemented in:

```text
ps20/pilot_sample.py       fixed 800/200 recording-level stratification
ps20/pilot_model.py        dynamic weighting (A) and local cross-attention (B)
ps20/pilot_train.py        12 epochs, two matched seeds
ps20/pilot_evaluate.py     DEV-only fixed-threshold reporting and weights
ps20/pilot_report.py       metrics, weight/attention figures, Chinese report
ps20/pilot_audit.py        independent isolation and artifact-hash audit
```

Run it with:

```bash
bash scripts/pilot_build.sh
ROOT="$PWD" CACHE=/root/ps20_cache/pilot \
  RUNS="$PWD/results/pilot_ab" bash scripts/pilot_train_all.sh
```

The completed local artifacts are under:

```text
data/pilot_v1/
results/pilot_ab/
reports/PILOT_SAMPLE_REPORT.md
reports/PILOT_REPORT.md
reports/PILOT_AUDIT.md
```

The pilot uses only TRAIN and DEV. It does not create or read an EVAL cache.
