# PS20 full A/B snapshot

This branch contains the full PartialSpoof A/B experiment prepared from the
2026-11-23 native 20ms label package.

## Data identity

- Train: `train_detector + train_edit = 6,345` recordings.
- Dev: `2,484` recordings.
- Eval: `3,562` recordings.
- Train UID order SHA256:
  `3b02c95393d0de6c632e7313312f53650879c369efe1923baf78566772b186f7`
- Dev UID order SHA256:
  `10bfc5d5e8ff2cf86b67702e48876b1115e23ec8f30352d73276958ea38c53e1`
- Eval UID order SHA256:
  `203792d5718e75e54614ad005386a3037cd9ddb83dd6dc7a93266dfc9c4252b1`
- Official labels use `1=real, 0=fake`; all training and evaluation code uses
  the inverted `1=fake, 0=real` convention.
- The WavLM encoder is the frozen public
  `microsoft/wavlm-base-plus` revision
  `4c66d4806a428f2e922ccfa1a962776e232d487b`.

## Compared methods

- `A`: four temporal resolutions with a per-20ms MLP and softmax weights.
- `B`: four temporal resolutions with independent local cross-attention from
  the 20ms query to the 40/80/160ms coarse tokens.

Both methods share the current SALF G2 WavLM layer fusion, CNN-BiGRU,
augmentation, optimizer, training budget and DEV selection protocol.

The A/B training run shown here used the following objective:

```text
main 20ms BCE      1.0
main 160ms BCE     0.0
coarse 160ms BCE   0.5
boundary BCE       0.1
consistency        0.05
```

The 160ms auxiliary target was derived only from native 20ms labels with
`any(fake)` over eight frames. No legacy 160ms annotation file was read.

## Completed outcomes

DEV multi-seed means:

| Method | Event-F1 | 0-40ms recall | 80-160ms recall | FPR |
|---|---:|---:|---:|---:|
| A | 84.8610 | 76.7074 | 80.4391 | 4.9998 |
| B | 84.9087 | 76.6180 | 79.1750 | 4.9997 |

Frozen EVAL multi-seed means:

| Method | Event-F1 | 0-40ms recall | 80-160ms recall | FPR |
|---|---:|---:|---:|---:|
| A | 73.4762 | 69.9369 | 74.6601 | 6.5297 |
| B | 73.9108 | 70.4968 | 72.8113 | 6.5720 |

The 95% paired bootstrap intervals of A-B alternate sign across seeds, so the
current evidence does not establish a stable winner. A is more stable and
cheaper to run; B has the slightly higher point estimate.

## Source and result map

```text
ps20/                         implementation
configs/full_ab.json          experiment configuration
scripts/full_ab_*.sh          data/cache/train/eval commands
reports/PHASE1_DATA_AUDIT.md  native-20ms data audit
reports/FULL_AB_REPORT.md     DEV report
reports/FULL_AB_TEST_REPORT.md frozen EVAL report
reports/FULL_AB_AUDIT.md      training isolation audit
reports/FULL_AB_TEST_AUDIT.md frozen test audit
results/full_ab/              metrics, histories, plots and selected weights
```

Raw large attention tensors are intentionally excluded from Git. Their
per-record statistics and visualisations are retained under `results/full_ab`.

## Design audit note

The A/B implementation aggregates each coarse window with a masked arithmetic
mean of valid 20ms features. The actual per-frame duration values are used for
losses and metrics, but not as coefficients in coarse feature pooling.
Consequently, window aggregation is not a duration-weighted mean and tail
partial frames are treated equally with complete frames inside the final
window. This is documented explicitly so the committed results are not
misrepresented as strictly duration-weighted pooling.

The all-20ms-loss pure baselines in `configs/baselines_20only.json` were added
for the next stage and are not part of the completed A/B numbers above.
