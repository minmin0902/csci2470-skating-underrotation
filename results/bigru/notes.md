# BiGRU

Code: `scripts/models/bigru.py` (model + training), `scripts/models/bigru_sweep.py` (runs everything below,
resumable: stop it any time and start it again, finished seeds are kept). Oscar job: `slurm/bigru.sh`.

## Model

- Per frame: the same input features as TCN / TCN+ (`tcn_plus.Features`, plain joints here)
  → Linear → LayerNorm → GELU → dropout → bidirectional GRU (hidden 64 per direction).
- Every clip is packed to its real length, so the backward GRU starts at the clip's last real frame,
  not at the zero padding (clips are padded to 225 frames, median length is 125).
- Masked mean + max pooling over time → dropout → one logit: the same head as the TCN.
- Training is the same as `tcn.py`: AdamW (lr 1e-3, weight decay 1e-3), batch 64, BCE with pos_weight,
  random left/right mirror, gradient clipping 1.0, at most 60 epochs, early stopping on val PR-AUC
  (patience 12), F1 threshold picked on val.
- Size: 54K parameters with one GRU layer, 128K with two (TCN 151K, ST-GCN++ 1.38M).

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
| base (hidden 64, 2 layers, dropout 0.2, lr 1e-3) | 0.571 ± 0.012 | **0.568 ± 0.007** (chosen) |
| `--hidden 32` | 0.553 ± 0.004 | 0.552 ± 0.031 |
| `--hidden 128` | 0.567 ± 0.012 | 0.558 ± 0.017 |
| `--layers 1` | **0.578 ± 0.026** (chosen) | 0.563 ± 0.019 |
| `--drop 0.4` | 0.571 ± 0.035 | 0.554 ± 0.023 |
| `--lr 5e-4` | 0.567 ± 0.007 | 0.550 ± 0.012 |

All six settings are within about 0.03 of each other, and val has only 31 under-rotated jumps, so the choice is
close to a coin flip between the top few. The val number is the best epoch's (that is what early stopping keeps),
so it is optimistic for every setting alike. Per-seed values: `val_sweep.csv`. Logs: `val_sweep/logs/`.

## Test (seeds 0-4, chosen settings)

| Model | Input | PR-AUC | ROC-AUC | F1 | val PR-AUC |
|---|---|---|---|---|---|
| BiGRU (`--layers 1`) | 2D final | 0.415 ± 0.016 (ensemble 0.429) | 0.759 | 0.47 | 0.593 |
| BiGRU (base) | 3D SAM 3D Body | 0.464 ± 0.033 (ensemble 0.472) | 0.789 | 0.46 | 0.571 |
| plain TCN, same job | 2D final | 0.400 ± 0.021 | 0.741 | 0.35 | 0.555 |
| plain TCN, same job | 3D SAM 3D Body | 0.387 ± 0.015 | 0.758 | 0.43 | 0.576 |

Mean ± std over seeds 0-4 (std with ddof=0, like the other README rows). The ensemble averages the 5 seeds'
probabilities. Test PR-AUC per seed:

- BiGRU 2D: 0.410, 0.396, 0.411, 0.444, 0.414. BiGRU 3D: 0.444, 0.503, 0.414, 0.464, 0.493.
- TCN 2D: 0.398, 0.433, 0.366, 0.396, 0.405. TCN 3D: 0.395, 0.396, 0.370, 0.367, 0.404.

Notes:

- The plain TCN in the same job (`tcn.py`, same `--same_clips_as`, same GPU) is the fair comparison.
  3D: BiGRU is clearly better (+0.077, Welch t-test over seeds p = 0.006). 2D: only +0.015 (p = 0.28), within noise.
  The t-test only counts seed-to-seed spread. The test set has 92 under-rotated jumps, so the real uncertainty is larger.
- Against the README's TCN rows (0.393 / 0.402) BiGRU is +0.022 (2D) and +0.062 (3D).
- BiGRU 3D is 0.049 above BiGRU 2D (p = 0.038 over seeds). For the TCN, 2D and 3D were within noise.
- No seed reached the 60-epoch cap (best epochs 12-40).
- Seeds 0-2 of the final runs give exactly the same val PR-AUC as in the val screen, so the runs repeat on the same
  setup. Other hardware or torch versions can shift the numbers a little.
- Predictions: `results/preds/bigru_2d.csv`, `results/preds/bigru_3d.csv`. Same columns as the team's other
  prediction files (name, split, jump, label, under, seed, prob), seeds 0-4 and mean, for val and test.
- Files here: `chosen.json` (setting picked per input), `final_2d.json`, `final_3d.json`, `tcn_rerun_2d.json`,
  `tcn_rerun_3d.json`, each with its `.log`, and the Slurm log `slurm_9866456.log`. The job wrote to
  `results/bigru_oscar/` and the files were moved here, so the commands in the logs show that folder.

## Reproduce

On Oscar, from the repo root (val screen, final runs and the matched TCN, about 15 minutes on one GPU):

```bash
mkdir -p logs && sbatch slurm/bigru.sh
```

Finished seeds are skipped, so to start from scratch move `results/bigru/` away first. Only the final runs:

```bash
python scripts/models/bigru.py --joints joints_25fps_final.npz --layers 1 --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_2d.csv
python scripts/models/bigru.py --joints joints3d_sam3db.npz --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_3d.csv
```

Ran on Oscar: job 9866456 on gpu2250 (NVIDIA RTX A5500), torch 2.11.0+cu128, up to 6 runs sharing the GPU,
13 minutes for everything.
