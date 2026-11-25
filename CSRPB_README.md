# CS-RPB full paired B0/B1 experiment

The experiment is isolated under `results/csrpb_full_20261125`. It uses source
commit `882a079f0faa70464a2b352491552db5099a9540`, the fixed native-20ms PS
split, and does not read REBR, P1, LPS, or `train_review`.

## Remote execution

```bash
cd /root/autodl-tmp/ps20_csrpb_full_20261125
nohup bash scripts/run_csrpb_full.sh all \
  > results/csrpb_full_20261125/logs/driver.outer.log 2>&1 &
```

The driver rebuilds the WavLM train layer cache under `/dev/shm`, runs the data
and model checks, trains B0/B1 concurrently for each seed, freezes all six DEV
selections, opens EVAL, measures paired latency, and writes the report.

Useful commands:

```bash
bash scripts/run_csrpb_full.sh preflight
bash scripts/run_csrpb_full.sh train
bash scripts/run_csrpb_full.sh dev
bash scripts/run_csrpb_full.sh eval
bash scripts/run_csrpb_full.sh report
```

Continuous status:

```bash
tail -F results/csrpb_full_20261125/logs/*.log
```

## Main outputs

- `checks.json`: machine-readable pre-training checks.
- `data_audit.json`: split, label, and cache provenance.
- `B{0,1}_{seed}/history.json`: every epoch and DEV threshold/metrics.
- `B{0,1}_{seed}/epochs/`: recoverable optimizer/RNG state per epoch.
- `B{0,1}_{seed}/best.pt`: selected DEV checkpoint and full-precision logit threshold.
- `frozen_dev.json`: immutable pre-EVAL selection plan.
- `B{0,1}_{seed}/test_metrics.json`: frozen EVAL result.
- `results_by_seed.csv`, `summary.json`: per-seed and mean/sample-SD tables.
- `bias_tables.json`, `attention_by_relative_time.{json,csv}`, `figures/`: CS-RPB diagnostics.
- `CSRPB_REPORT_ZH.md`: Chinese report.

CS-RPB indexing uses the nominal token center:

```text
delta_ms = 20 * [factor * (j + 0.5) - (t + 0.5)]
```

The bias is added after scaled dot-product scoring and before the unchanged
validity mask. It is zero-initialized and adds 280 parameters.
