# ST-GCN++ on 2D joints

Code: `scripts/models/stgcn.py` (Oscar job: `slurm/stgcn.sh`). Kathy.

## Model

ST-GCN++ from PYSKL (Duan et al., ACM MM 2022), re-written in plain PyTorch on top of the shared `common.py`.
Each of the 10 blocks does a graph conv over the 17 COCO joints, where every joint is mixed with the joints it is connected to in the skeleton. The adjacency is learnable and starts as the skeleton. Then comes a multi-scale conv over time (dilation 1/2/3/4, max-pool, 1x1).
Channels go 64 -> 128 -> 256, and time is halved at blocks 5 and 8. After that: mean pooling over the real frames and joints, then one logit.
The model has 1.38M parameters (TCN: 0.15M).

Changes from PYSKL for our task:
- binary output with BCE + pos_weight (same as TCN)
- every frame is kept (PYSKL resamples each clip to 100 frames, which would change how fast the spin looks)
- padded frames are masked, so a clip's prediction doesn't depend on its batch

## Setup

Same as the other rows of the README table:
- input: `joints_25fps_final.npz`, normalised by `make_arrays()`
- clips: the ones in both 2D and 3D files (2063 train / 238 val / 555 test)
- training: mirror augmentation, early stopping on val PR-AUC (patience 12, max 60 epochs), threshold picked on val
- 5 seeds (0-4), mean ± std
- default optimizer = `tcn.py`: AdamW, lr 1e-3, weight decay 1e-3, batch 64
- settings chosen on val PR-AUC only; test is only used for the final numbers

Runs on an Oscar GPU (L40S / A5000) take ~5 s per epoch and ~2 min per seed.

## Results (test, 5 seeds)

| Setting | Test PR-AUC | Ensemble | ROC-AUC | F1 | Val PR-AUC |
|---|---|---|---|---|---|
| default (AdamW) | 0.372 ± 0.014 | 0.415 | 0.735 | 0.38 | 0.576 ± 0.039 |
| smaller model (`--base 32`, 0.36M params) | 0.397 ± 0.034 | 0.429 | 0.731 | 0.39 | 0.525 ± 0.035 |
| dropout (`--drop 0.2`) | 0.362 ± 0.032 | 0.398 | 0.731 | 0.35 | 0.575 ± 0.040 |
| joints + bones (`--feats j,b`) | 0.390 ± 0.034 | 0.434 | 0.753 | 0.41 | 0.526 ± 0.036 |
| **PYSKL optimizer** (`--opt sgd --lr 0.1 --wd 5e-4 --cosine`) | **0.414 ± 0.039** | **0.457** | 0.745 | 0.45 | **0.577 ± 0.027** |
| *TCN 2D (for reference)* | *0.393 ± 0.020* | | *0.757* | *0.39* | |

Ensemble = average of the 5 seeds' predicted probabilities, with the threshold picked on val.

## What we learned

- **ST-GCN++ is about the same as TCN, not better.** The setting picked on val (PYSKL optimizer, val 0.577) gets 0.414 ± 0.039 on test, which is within noise of TCN's 0.393 ± 0.020. This matches Judy's CTR-GCN result: adding the skeleton graph doesn't clearly help with our single-camera 2D joints.
- **The optimizer mattered more than changes to the model.** SGD + cosine (PYSKL's recipe) was +0.04 over AdamW. A smaller model, dropout or bone inputs gave no consistent gain.
- **It overfits, in every setting.** Train loss keeps going down while val PR-AUC stops improving after ~13-16 epochs (SGD: ~28). On average val falls 0.13-0.16 from its best epoch to the last 5 epochs (SGD: 0.09). The smaller model and dropout did not reduce this. The model has 9x more parameters than TCN and only ~290 under-rotated training jumps. Early stopping keeps the best-val weights, so the reported numbers come from before the drop. See `training_curves.png`.
- **Val and test often disagree.** The smaller model and bones were clearly lower on val but higher on test. Val has only 238 jumps (~31 under-rotated), so it is noisy. Note that the best val setting is only 0.001 above the default.

## Checks

- Clip identities and counts match the team protocol (2063 / 238 / 555). The baselines reproduce the README numbers (0.166 / 0.233).
- Parameter count matches PYSKL's ST-GCN++: 1.39M when counted in their NTU setting (25 joints), without the classifier.
- Padding: in eval mode, a clip's probability is the same whether it runs alone or padded to 225 frames inside a batch (max difference 1e-7). This holds for any weights, because padded frames are zeroed before every conv over time. Judy's probe found drift for CTR-GCN (0.045 at +64 frames) and TCN (0.0003).
- The simplified version of the script gives the same results as the first version (same seed, max difference 1e-5).

Environment: Oscar GPUs with torch 2.11.0+cu128. Default ran on an L40S; base 32, dropout and SGD on an RTX 3090; bones on an RTX A5000. Different GPUs can shift results slightly.

## Reproduce

```bash
sbatch slurm/stgcn.sh                                            # default
sbatch slurm/stgcn.sh --opt sgd --lr 0.1 --wd 5e-4 --cosine      # selected setting
sbatch slurm/stgcn.sh --base 32        # / --drop 0.2 / --feats j,b
```

## Files in this folder

- `stgcn_joints_25fps_final[_options].json`: per-seed scores, mean, std, ensemble and baselines for each run
- `preds/`: per-clip predicted probabilities for val and test, per seed and seed mean (same CSV format as `tcn_plus.py`)
- `training_curves.png` / `.pdf`: train loss and val PR-AUC per epoch for all 25 runs, made from the logs by `python scripts/analysis/plot_stgcn_curves.py`
- `logs/`: full training logs (`stgcn_9828989.out` = default, `9830112` base 32, `9830113` dropout, `9830114` bones, `9830117` SGD)

The script writes new runs to `results/` and `results/preds/`. They were moved here by hand.
