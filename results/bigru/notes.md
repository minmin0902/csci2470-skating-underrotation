# BiGRU

Code: `scripts/models/bigru.py` (model + training), `scripts/models/bigru_sweep.py` (runs everything below,
resumable: stop it any time and start it again, finished seeds are kept).

## Model

- Per frame: the same input features as TCN / TCN+ (`tcn_plus.Features`, plain joints here)
  → Linear → LayerNorm → GELU → dropout → bidirectional GRU (hidden 64 per direction).
- Every clip is packed to its real length, so the backward GRU starts at the clip's last real frame,
  not at the zero padding (clips are padded to 225 frames, median length is 125).
- Masked mean + max pooling over time → dropout → one logit: the same head as the TCN.
- Training is the same as `tcn.py`: AdamW (lr 1e-3, weight decay 1e-3), batch 64, BCE with pos_weight,
  random left/right mirror, gradient clipping 1.0, at most 60 epochs, early stopping on val PR-AUC
  (patience 12), F1 threshold picked on val.

## Data

Same clips as every row of the README table: clips in both `joints_25fps_final.npz` and `joints3d_sam3db.npz`
(`--same_clips_as`). Train 2063 / val 238 / test 555 jumps, under-rotated 14.2% / 13.0% / 16.6%.
Val is `common.val_split` (taken from train, by program).

## Choosing the settings (val only, test not used)

One change at a time from the base setting (hidden 64, 2 layers, dropout 0.2, lr 1e-3), 3 seeds (0, 1, 2) each,
for both inputs. The rule was fixed before any test run: for each input, take the setting with the highest mean
val PR-AUC, then train seeds 0-4 once with it and report test.

Val PR-AUC, mean ± std over 3 seeds:

| Setting | 2D final | 3D SAM 3D Body |
|---|---|---|
| base (hidden 64, 2 layers, dropout 0.2, lr 1e-3) | 0.571 ± 0.014 | 0.553 ± 0.037 |
| `--hidden 32` | 0.540 ± 0.009 | 0.578 ± 0.018 |
| `--hidden 128` | 0.546 ± 0.007 | 0.578 ± 0.007 |
| `--layers 1` | 0.570 ± 0.019 | **0.583 ± 0.031** (chosen) |
| `--drop 0.4` | **0.602 ± 0.027** (chosen) | 0.580 ± 0.017 |
| `--lr 5e-4` | 0.567 ± 0.005 | 0.543 ± 0.023 |

Val has only 31 under-rotated jumps, so most of these gaps are noise: for 3D the top four settings are within 0.005.
The val number is the best epoch's (that is what early stopping keeps), so it is optimistic for every setting alike.
Per-seed values: `val_sweep.csv`. Logs: `val_sweep/logs/`.

## Test (seeds 0-4, chosen settings)

| Model | Input | PR-AUC | ROC-AUC | F1 | val PR-AUC |
|---|---|---|---|---|---|
| BiGRU (`--drop 0.4`) | 2D final | 0.420 ± 0.023 (ensemble 0.430) | 0.751 | 0.47 | 0.593 |
| BiGRU (`--layers 1`) | 3D SAM 3D Body | 0.434 ± 0.029 (ensemble 0.437) | 0.774 | 0.44 | 0.586 |
| plain TCN rerun | 2D final | 0.373 ± 0.020 | 0.747 | 0.37 | 0.558 |
| plain TCN rerun | 3D SAM 3D Body | 0.376 ± 0.021 | 0.743 | 0.37 | 0.579 |

Mean ± std over seeds 0-4 (std with ddof=0, like the other README rows). The ensemble averages the 5 seeds'
probabilities. Test PR-AUC per seed:

- BiGRU 2D: 0.399, 0.432, 0.458, 0.393, 0.420. BiGRU 3D: 0.395, 0.447, 0.413, 0.438, 0.478.
- TCN 2D: 0.407, 0.372, 0.346, 0.378, 0.360. TCN 3D: 0.388, 0.411, 0.357, 0.363, 0.358.

Notes:

- The plain TCN rerun (`tcn.py`, same `--same_clips_as`, same laptop, 1 thread) is the fair comparison.
  BiGRU is about 0.05 PR-AUC above it on both inputs. Welch t-test over seeds: p = 0.016 (2D), 0.012 (3D).
  That only counts seed-to-seed spread. The test set has 92 under-rotated jumps, so the gap is less certain than p suggests.
- The rerun TCN is lower than the README's TCN rows (0.393 / 0.402). Judy's matched 3D rerun also gave 0.374.
  Against the README rows the gap is about 0.03.
- 2D vs 3D BiGRU: 0.014 apart, within noise, like for the TCN.
- Two 2D seeds reached the 60-epoch cap before early stopping (best epochs 50 and 57). The cap is the same as the
  TCN's and was not changed after seeing test.
- Seeds 0-2 of the final runs give exactly the same val PR-AUC as in the val screen, so the runs repeat exactly on this machine.
- Predictions: `results/preds/bigru_2d.csv`, `results/preds/bigru_3d.csv`. Same columns as the team's other
  prediction files (name, split, jump, label, under, seed, prob), seeds 0-4 and mean, for val and test.
- Files here: `chosen.json` (setting picked per input), `final_2d.json`, `final_3d.json`, `tcn_rerun_2d.json`,
  `tcn_rerun_3d.json`, each with its `.log`.

## Reproduce

```bash
python scripts/models/bigru_sweep.py          # val screen, then the final runs (+ matched plain-TCN rerun)
```

or only the final runs:

```bash
python scripts/models/bigru.py --joints joints_25fps_final.npz --drop 0.4 --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_2d.csv
python scripts/models/bigru.py --joints joints3d_sam3db.npz --layers 1 --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_3d.csv
```

Ran on a laptop CPU (14 cores), torch 2.14.1, one process with 1 thread per seed (`--jobs 5 --threads 1`).
The seconds in the logs are wall-clock and include time the laptop was asleep.
