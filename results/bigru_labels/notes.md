# Finer labels (BiGRU)

The judges' mark says how much rotation was missing: `q` (a quarter turn), `<` (more than a quarter, less than half)
and `<<` (half a turn or more, downgraded). Every model so far trains on ok vs under-rotated, which lumps these three
together. Does training on the level help?

Code: `bigru.py --target ordinal` / `--aux W`, `scripts/models/bigru_labels.py` (runs everything below),
`scripts/analysis/label_levels.py` (per-level analysis, works on any prediction CSV). Oscar job: `slurm/bigru_labels.sh`.

## Setup

- BiGRU with the settings picked on val in `results/bigru/` (2D: one GRU layer, 3D: base), the same clips
  (train 2063 / val 238 / test 555), the same training loop and seeds 0-4.
- Levels in train: ok 1770, q 51, `<` 196, `<<` 46. In test: ok 463, q 14, `<` 60, `<<` 18.
- Variants:
  - **binary**: the usual target, rerun in the same job (the matched baseline).
  - **ordinal**: one severity score s and a learned cut-off per level. The logits for "at least q", "at least `<`" and
    "at least `<<`" are s + cut_k (CORAL-style), each trained with the same BCE and pos_weight as the binary target.
    "At least q" is exactly the binary target, so it is the score that gets evaluated.
  - **aux 0.5 / aux 1**: the binary head as before, plus the same ordinal head on the shared features, with loss
    weight 0.5 / 1.
- The rule was fixed before running: the variant with the best mean val PR-AUC is the one to use. Test is reported
  for every variant, so the comparison is visible. All variants report the same binary PR-AUC as the README table.
- With `--target binary` the code gives exactly the same numbers as before the change (checked epoch by epoch).

## Results (test, seeds 0-4)

| Input | Variant | Val PR-AUC | Test PR-AUC | Ensemble | ROC-AUC | F1 | vs binary |
|---|---|---|---|---|---|---|---|
| 2D | binary | 0.578 ± 0.025 | 0.433 ± 0.024 | 0.441 | 0.768 | 0.47 | |
| 2D | ordinal | 0.545 ± 0.021 | 0.427 ± 0.018 | 0.441 | 0.760 | 0.48 | −0.006 (p = 0.70) |
| 2D | aux 0.5 | 0.580 ± 0.016 | 0.416 ± 0.012 | 0.423 | 0.756 | 0.44 | −0.017 (p = 0.25) |
| 2D | aux 1 (best val) | 0.589 ± 0.042 | 0.418 ± 0.019 | 0.419 | 0.760 | 0.48 | −0.015 (p = 0.37) |
| 3D | binary | 0.581 ± 0.030 | 0.459 ± 0.031 | 0.464 | 0.786 | 0.47 | |
| 3D | ordinal (best val) | 0.584 ± 0.027 | 0.439 ± 0.017 | 0.450 | 0.781 | 0.44 | −0.019 (p = 0.31) |
| 3D | aux 0.5 | 0.570 ± 0.008 | 0.443 ± 0.022 | 0.437 | 0.790 | 0.45 | −0.015 (p = 0.44) |
| 3D | aux 1 | 0.572 ± 0.025 | 0.444 ± 0.035 | 0.437 | 0.785 | 0.42 | −0.015 (p = 0.54) |

p is a Welch t-test over the 5 seeds against the binary run of the same input (seed noise only).

Per level (test, seed-mean predictions; `scripts/analysis/label_levels.py`):

| Input | Variant | Mean score: ok / q / `<` / `<<` | AUC vs ok: q / `<` / `<<` | Level vs score (Spearman) |
|---|---|---|---|---|
| 2D | binary | 0.40 / 0.64 / 0.65 / 0.65 | 0.77 / 0.77 / 0.79 | 0.02 |
| 2D | ordinal | 0.37 / 0.60 / 0.61 / 0.61 | 0.75 / 0.77 / 0.79 | 0.01 |
| 3D | binary | 0.34 / 0.61 / 0.63 / 0.62 | 0.79 / 0.80 / 0.83 | −0.01 |
| 3D | ordinal | 0.34 / 0.59 / 0.61 / 0.59 | 0.75 / 0.80 / 0.81 | 0.00 |

The aux variants look the same (all rows in `summary.csv`). Over single seeds, the Spearman correlation of the ordinal
models is 0.00 ± 0.02. The other models' predictions show the same: the main BiGRU run 0.00 (3D) / 0.01 (2D),
ST-GCN++ with SGD −0.07.

## What we learned

- **Finer labels don't raise PR-AUC.** Every variant is a little below the binary target (−0.006 to −0.019), all within
  noise. Val would pick aux 1 for 2D and ordinal for 3D, but their val leads (0.011 and 0.003) are far inside the seed
  spread, and neither helps on test.
- **The models can't tell the levels apart, even when trained to.** The ordinal model is pushed to score `<<` above
  `<` above q, yet on test it gives all three the same score, and a downgrade (half a turn or more missing) is no
  easier to catch than a q (a quarter turn). If the 17 joints at 25 fps showed how far the skater had turned when the
  blade hit the ice, half a turn should be far easier to see than a quarter. So the joints seem to show *that* a
  landing went wrong, but not *how much* rotation was missing.
- **For the team's two problems:** this points more at problem B (what the input can show: the landing is 1-2 frames
  at 25 fps and there is no blade) than at problem A (too few examples). Read it together with the learning curve
  (`scripts/models/learning_curve.py`): if test PR-AUC is also flat as the training set grows, that is a second sign
  that more jumps of the same kind won't help much, and the landing frames are the place to look.
- **Caveats:** test has only 14 q and 18 `<<` jumps, so a per-level AUC moves by about ±0.07 and the Spearman
  correlation by about ±0.1 from noise alone. The level labels may themselves be noisy at the q / `<` border. The
  `<<` cut-off learns from just 46 training jumps. Train predictions weren't saved, so we don't know whether the
  ordinal model separates the levels on train and fails to carry it over, or never separates them.
- **Run to run:** the binary baseline here (RTX 3090) got 0.433 (2D) and 0.459 (3D); the main BiGRU run in the README
  (RTX A5500, same code) got 0.415 and 0.464. Different GPUs move the numbers by up to about 0.02, so compare variants
  within one job, as above.

## Files and reproduce

`summary.csv` (every row and per-level column), `<input>_<variant>.json` + `.log`, `preds/<input>_<variant>.csv`
(team prediction format), `slurm_10019417.log` (job log; the run took 8 minutes on one RTX 3090, torch 2.11.0+cu128).

```bash
mkdir -p logs && sbatch slurm/bigru_labels.sh                          # on Oscar
python scripts/analysis/label_levels.py results/bigru_labels/preds/*.csv
```
