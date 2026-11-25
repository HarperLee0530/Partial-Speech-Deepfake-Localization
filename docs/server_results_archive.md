# Server results archive after 2026-11-25 cleanup

This directory is retained as a data and results archive for experiments through
2026-11-23. Its runnable code, configurations, scripts, and dependency copies
were removed after the unified baseline and the B0/B1 CS-RPB implementation were
moved to the canonical project directory.

Retained:

- `data/` — fixed native-20ms manifests, labels, and source metadata.
- `results/` — completed DEV/EVAL metrics, checkpoints, logs, and reports.
- `reports/` — retained result documentation.
- `runs/` — retained historical training artifacts.
- label archives and audio references.

Canonical runnable project:

```text
/root/autodl-tmp/ps20_csrpb_full_20261125
```

Historical results must not be mixed into the new baseline without explicitly
documenting the source code, protocol, and label version.
