# Results in detail

The short version is in the [main README](../README.md#results). This page has the full tables and notes for every experiment.
Paths like `scripts/...` and `dataset/...` are from the top of the repository.

Contents: [baselines and models](#baselines-and-models) · [what limits the score, and the final model](#what-limits-the-score-and-the-final-model) · [ST-GCN++ ablations](#st-gcn-ablations-2d-5-seeds-each-settings-picked-on-val) · [additional development experiments](#additional-development-experiments-after-the-initial-3d-tcn-submission) · [how we got to the final joints](#how-we-got-to-the-final-joints) · [fine-tuning RTMPose-x](#fine-tuning-rtmpose-x)

## Baselines and models

Test set, 555 jumps (~17% under-rotated). **PR-AUC** is the main number (under-rotated = positive).
The models in this table use the same split and metrics (`scripts/models/common.py`). The [2D fine-tuning comparison](#fine-tuning-rtmpose-x) uses a smaller validation set.

**Baselines**

| Baseline | What it does | PR-AUC | ROC-AUC |
|---|---|---|---|
| always ok | says "ok" for every jump (PR-AUC = share of under-rotated jumps) | 0.166 | 0.500 |
| jump-type prior | how often that jump (e.g. 4Lz) was under-rotated in train | 0.233 | 0.610 |

**Models** (mean ± std over 5 seeds, same clips for every row)

| Model | Input | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|---|
| TCN | 2D final (`joints_25fps_final`) | 0.393 ± 0.020 | 0.757 | 0.39 |
| TCN | 3D SAM 3D Body (`joints3d_sam3db`) | 0.402 ± 0.020 | 0.763 | 0.44 |
| TCN+ (`--meta --vel --angles`) | 2D final | 0.394 ± 0.031 (ensemble 0.428) | 0.754 | 0.37 |
| TCN+ (`--angles`) | 3D SAM 3D Body | 0.379 ± 0.022 (ensemble 0.388) | 0.757 | 0.37 |
| BiGRU (`--layers 1`) | 2D final | 0.415 ± 0.016 (ensemble 0.429) | 0.759 | 0.47 |
| BiGRU | 3D SAM 3D Body | 0.464 ± 0.033 (ensemble 0.472) | 0.789 | 0.46 |
| ST-GCN++ | 2D final | 0.372 ± 0.014 (ensemble 0.415) | 0.735 | 0.38 |
| ST-GCN++ (`--opt sgd --lr 0.1 --wd 0.0005 --cosine`) | 2D final | 0.414 ± 0.039 (ensemble 0.457) | 0.745 | 0.45 |
| ST-GCN++ | 3D SAM 3D Body | 0.437 ± 0.034 (ensemble 0.492) | 0.775 | 0.42 |
| **BiGRU, trained on solo jumps + jump combinations (final model)** | 3D SAM 3D Body | **0.497 ± 0.021 (ensemble 0.528)** | 0.821 | 0.49 |

The last row is tested on the same 555 jumps but trained with 1,116 extra clips (see [below](#what-limits-the-score-and-the-final-model)).

For TCN, 2D and 3D are within noise of each other (0.009 apart, std 0.020). For BiGRU and ST-GCN++, 3D is better (+0.05 and +0.07). F1 uses a threshold picked on validation and moves a lot between seeds.

For 3D TCN+, we screened metadata, velocity, and angle features, then evaluated angles-only over 5 seeds. Attention pooling and lower-learning-rate pilots did not improve validation performance. The matched plain 3D TCN baseline in this run achieved 0.374 ± 0.016 PR-AUC (ensemble 0.382), so the angles improvement was small. Predictions are in `results/preds/tcn_plus_3d_angles.csv`.

The matched baseline differs from the earlier 0.402 result above; exact clip identities, validation splits, and run versions should be checked before comparing those runs directly.

For BiGRU (run on an Oscar GPU), we tried six settings (hidden size, layers, dropout, learning rate) with 3 seeds each on validation only and kept the best: one GRU layer for 2D, the base setting (two layers) for 3D. A plain TCN run in the same job on the same clips gave 0.400 ± 0.021 (2D) and 0.387 ± 0.015 (3D). So BiGRU is clearly better on 3D (+0.077, Welch t-test over seeds p = 0.006) but only within noise on 2D (+0.015, p = 0.28). The t-test counts seed noise only, not test-set noise. Details: [notes](bigru/notes.md). Predictions: `results/preds/bigru_2d.csv`, `results/preds/bigru_3d.csv`.

<a id="finer-labels"></a>
**Finer labels (BiGRU).** The marks say how much rotation was missing (q < `<` < `<<`), but every model above trains on ok vs under-rotated. We trained BiGRU on the level instead (an ordinal target, or the binary target plus an ordinal head), with the same clips and 5 seeds, against a binary run in the same job. No variant beat the binary target (test PR-AUC −0.006 to −0.019, all within noise). More telling: even the model trained on the levels gives q, `<` and `<<` jumps the same score (rank correlation between level and score 0.00), so a downgrade (half a turn or more missing) is no easier to catch than a q. The joints seem to show that a landing went wrong, but not how much rotation was missing, which points at what 17 joints at 25 fps can show rather than at the number of examples. Details: [notes](bigru_labels/notes.md).

## What limits the score, and the final model

BiGRU on 3D joints, 5 seeds, same test jumps. Ensemble = mean of the seeds' scores. CI = 95% bootstrap over the test jumps.

### Guess A: too few examples

- **Augmentation** (speed ±10%, body rotation ±10°): −0.011 to +0.017, within noise. `results/bigru_augment/`
- **Learning curve** (25 / 50 / 75 / 100% of the training programs): 0.374 → 0.411 → 0.421 → 0.459, still rising. `results/learning_curve.json`
- **Jump combinations.** We cut the 1,277 combinations (e.g. 3Lz+3T) of the train programs like the solo jumps and labelled a clip under-rotated if at least one of its jumps is. Val and test stay solo jumps. Three runs gave +0.062, +0.083 and +0.060 for the ensemble, every CI above zero. Cutting a combination into single jumps was not better, so we keep it whole. `scripts/models/bigru_combos.py`, `results/combos/`

| Train on | Clips (under-rotated) | Test PR-AUC | Ensemble | ROC-AUC |
|---|---:|---:|---:|---:|
| solo jumps only | 2,063 (293) | 0.440 ± 0.024 | 0.445 | 0.776 |
| solo jumps + combinations | 3,179 (492) | **0.497 ± 0.021** | **0.528** | 0.821 |

### Guess B: what the model looks at

- **Which part of the jump the model uses** (`scripts/models/where_looks.py`). We hid one part of every test clip or showed only one part, without training again. Flight + landing alone (1 second) gives 0.466 of the full 0.528; take-off + flight gives 0.305; before the take-off gives 0.217. Hiding a 9-frame window only hurts around the landing. So the model decides from the landing, not from the rotation in the air.
- **Under-rotation or just a bad jump?** (`scripts/models/score_vs_goe.py`) The judges also give an execution score (−5 to +5), which is low for a fall even when the jump is fully rotated. 29 of the model's 31 false alarms are fully rotated jumps that went wrong, and among the jumps that went wrong it can hardly tell the two apart.

| Execution score | Jumps (under-rotated) | Under-rotated caught | False alarms | ROC-AUC, under-rotated vs ok |
|---|---:|---:|---:|---:|
| −2 or lower (jump went wrong) | 141 (68) | 43 of 68 | 29 of 73 | 0.637 |
| between −2 and 0 | 58 (20) | 6 of 20 | 0 of 38 | 0.839 |
| 0 or higher (clean) | 356 (4) | 0 of 4 | 2 of 352 | 0.657 |

### Trying to fix B

- **Changing the training did not fix it** (`scripts/models/bigru_hardneg.py`). A bigger loss weight (1 → 3 → 6) on the fully rotated jumps that went wrong made the ensemble worse, 0.466 → 0.394 → 0.348. The model just stops flagging failed jumps, also the under-rotated ones.
- **Changing the input: the feet help a little** (`scripts/data/pack_sam3d_feet.py`, `scripts/models/bigru_feet.py`, 10 seeds). The judges look at where the blade points, but the 17 joints stop at the ankle. SAM 3D Body gives 70 joints, so we added big toe, small toe and heel of each foot. +0.040 for the ensemble (CI +0.002 to +0.072; +0.042 in a first run with 5 seeds). All 70 joints are worse than the feet alone, and the feet do not fix the "bad jump" confusion (last column). A third check with 20 seeds (`results/feet20/`) gives no clear gain: ensemble 0.497 (17 joints) against 0.498 (with the feet), +0.002 (CI −0.035 to +0.036). So for BiGRU the feet effect is within run-to-run noise.

| Input | Test PR-AUC | Ensemble | ROC-AUC among jumps that went wrong |
|---|---:|---:|---:|
| 17 joints | 0.467 ± 0.052 | 0.478 | 0.616 |
| 17 joints + feet (23) | **0.490 ± 0.026** | **0.517** | 0.626 |
| all 70 joints | 0.444 ± 0.033 | 0.467 | 0.593 |

- **Changing the input: more frames does not help** (`scripts/data/rife_landing.py` → `extract_3d_landing.py` → `pack_landing.py` → `scripts/models/bigru_fps.py`, `slurm/land100_all.sh`, `slurm/land100_sam3d.sh`, `slurm/after_50fps.sh`). For every solo jump we cut 1 second around the landing (6 frames before the flight peak to 19 after), made it 100 fps with RIFE and ran SAM 3D Body on the new frames (the 100 fps pass was not finished, so we compare 25 and 50 fps). Same clips, same window, one BiGRU per frame rate. "Stretched" is the 25 fps joints linearly interpolated to 97 frames: a longer sequence with no new information. `results/fps/` (17 joints), `results/fps_feet/` (23 joints).

| Window input (1 s, solo jumps) | Frames | Test PR-AUC | Ensemble | Ensemble vs 25 fps (CI) | ROC-AUC among jumps that went wrong |
|---|---:|---:|---:|---:|---:|
| 25 fps | 25 | 0.432 ± 0.016 | 0.444 | | 0.602 |
| 25 fps, stretched | 97 | 0.450 ± 0.017 | 0.459 | +0.015 (−0.016 to +0.055) | 0.617 |
| 50 fps (RIFE) | 49 | 0.447 ± 0.033 | 0.470 | +0.025 (−0.002 to +0.057) | 0.624 |
| 25 fps, 23 joints | 25 | 0.391 ± 0.027 | 0.401 | | 0.581 |
| 25 fps, stretched, 23 joints | 97 | 0.420 ± 0.013 | 0.447 | +0.046 (+0.016 to +0.078) | 0.616 |
| 50 fps (RIFE), 23 joints | 49 | 0.416 ± 0.029 | 0.432 | +0.031 (−0.014 to +0.069) | 0.618 |

  50 fps is never better than the stretched 25 fps, so the RIFE frames add nothing the model can use. Turn count (`scripts/data/turn_check.py`, `results/turn_check/results.txt`): on the 2,440 fully rotated jumps, the turns counted in the second half of the flight follow the planned rotations with a correlation of 0.25 (25 fps) and 0.22 (50 fps), 0.30 and 0.28 after fixing left/right swaps. At 50 fps more clips have a step against the spin (33% against 19%). Quads and triples get almost the same count (median 2.3 against 2.0 turns at 25 fps). So the rotation is not clearly in the joints, at either frame rate.
- **Changing the input: a picture of the landing makes it worse** (`scripts/data/extract_img_landing.py`, `scripts/models/bigru_img.py`, `slurm/img_land.sh`). ResNet-50 (ImageNet, frozen) on the 25 real frames of the same window, two crops: the whole skater, and the lower 45% of the skater box (legs, feet about 2x bigger). 32 PCA dimensions per crop, fitted on train, added to the joints of every frame. Solo jumps only. The job hit its time limit before the image-only row and before writing a json, so the table is copied from the log: `results/img/results.txt`, example crops in `results/img/examples/`.

| Input | Test PR-AUC | Ensemble | ROC-AUC among jumps that went wrong | Caught / false alarms |
|---|---:|---:|---:|---:|
| joints (17 + feet) | **0.453 ± 0.030** | **0.456** | 0.576 | 34 of 92 / 27 |
| joints + image, whole skater | 0.408 ± 0.019 | 0.418 | 0.558 | 20 of 92 / 19 |
| joints + image, legs | 0.402 ± 0.013 | 0.400 | 0.556 | 18 of 92 / 17 |

- **Changing the input: the FineFS video features make it worse** (`scripts/models/vst_probe.py`). FineFS ships Video Swin Transformer features, 185 vectors per program (about one per second). We took the vectors that cover each jump, trained a logistic regression on them, and mixed its score with the joints model. `results/vst_probe/`

| Input | Test PR-AUC | ROC-AUC | ROC-AUC among jumps that went wrong |
|---|---:|---:|---:|
| video features only | 0.294 | 0.622 | 0.592 |
| joints (BiGRU, 17 + feet) | **0.517** | 0.837 | 0.626 |
| joints + video features | 0.438 | 0.784 | 0.636 |

  Joints + video against joints: −0.079 (CI −0.156 to +0.008).

The feet and all-70 experiments use one script for any number of joints. Its 17-joint model is the final model again, but its ensemble (0.47–0.48) is lower than in the three `bigru_combos.py` runs (0.49–0.53). That is run-to-run difference, so compare rows inside one table only.

## ST-GCN++ ablations (2D, 5 seeds each, settings picked on val)

ST-GCN++ is in `scripts/models/stgcn.py`. It uses `common.py` like TCN, so the input, split, training loop and metrics are all the same. Each block first mixes every joint with the joints it is connected to in the skeleton, then looks across frames. It has 1.38M parameters, about 9 times as many as TCN. We keep every frame instead of resampling each clip to a fixed length, so the spin speed stays the same, and padded frames are ignored.

| Setting | Val PR-AUC | Test PR-AUC | Test ensemble |
|---|---:|---:|---:|
| Default, AdamW like TCN | 0.576 ± 0.039 | 0.372 ± 0.014 | 0.415 |
| Smaller model, half the channels | 0.525 ± 0.035 | 0.397 ± 0.034 | 0.429 |
| Dropout 0.2 | 0.575 ± 0.040 | 0.362 ± 0.032 | 0.398 |
| Joints + bone vectors | 0.526 ± 0.036 | 0.390 ± 0.034 | 0.434 |
| SGD + cosine, the original ST-GCN++ recipe | **0.577 ± 0.027** | 0.414 ± 0.039 | 0.457 |

SGD + cosine had the best val PR-AUC, only 0.001 above the default, so both are in the main table above. Neither clearly beats 2D TCN at 0.393 ± 0.020: both are about one std away. The CTR-GCN results below didn't beat TCN either, so adding the skeleton graph doesn't seem to help much with single-camera 2D joints. The optimizer mattered more than the model changes. SGD + cosine was 0.04 better than AdamW on test, while the smaller model, dropout and bones gave no consistent gain.

Every setting overfits. Train loss keeps going down, but val PR-AUC stops improving after about 15 epochs and then drops by 0.13–0.16. With SGD + cosine this happens later, around epoch 28, and the drop is smaller, about 0.09. Early stopping keeps the best-val weights, so the numbers above come from before the drop. A smaller model and dropout didn't fix it. We think there are just too few under-rotated jumps to train on, about 290, for a model this size. Val is also noisy, with only 238 jumps and about 31 of them under-rotated. The smaller model and bones were clearly worse on val but better on test.

Details: [notes](stgcn/notes.md) and [training curves](stgcn/training_curves.png).

## Additional development experiments (after the initial 3D TCN submission)

These studies use different evaluation scopes. **Val/outer-fold scores below
are not entries in the final-test model table above.** No new 13-joint or
CTR-GCN test score is included.

**Late 2D+3D score fusion — five-model ensembles**

| Method | Val AP | Test AP | Test ROC-AUC | Test F1 |
|---|---:|---:|---:|---:|
| 2D TCN+ ensemble | 0.568 | 0.428 | 0.775 | 0.419 |
| 3D angles ensemble | 0.627 | 0.388 | 0.776 | 0.480 |
| Val-selected score fusion | 0.627 | 0.388 | 0.776 | 0.480 |

Only `seed="mean"` rows were used;238 val/555 test clip identities and labels
were aligned. A fixed weight grid 0,.05,..., 1 selected **w2D=0, w3D=1** on val
AP, so the selected method was just 3D. We did not reselect the weight on test.
This did not improve test AP. F1 thresholds were chosen on val. This is score
fusion, not a newly trained multimodal feature-fusion model.
Details: [fusion records](fusion_2d3d/notes.txt).

**3D TCN input ablations — original development split, Val AP only**

| Input | Seeds | Mean Val AP ± std | Ensemble Val AP |
|---|---|---:|---:|
| 17 COCO joints, raw TCN | 0–4 | 0.568 ± 0.015 | 0.560 |
| 13 joints, remove eyes/ears | 0–4 | 0.588 ± 0.029 | 0.640 |

The 13-joint model won 3/5 paired seeds. Its added seeds 2–4 had mean gain −0.0013,
so the initial single-model advantage did not persist consistently. First-layer
parameter counts also change with input dimension; improvement cannot be
attributed exclusively to removing noisy facial measurements.

Matched two-seed pilots (0, 1):

| Input | Mean Val AP | Ensemble Val AP |
|---|---:|---:|
| 13 joints | 0.610 | 0.617 |
| 13 joints + bone vectors | 0.587 | 0.590 |
| 13 joints + angles | 0.613 | 0.642 |

Bone vectors were lower than coordinates alone in both seeds. Angles helped
one seed and hurt the other; mean gain was only 0.0029. Neither met its
predeclared five-seed extension gate. No meta, velocity or new augmentation
was enabled. Details: [joint ablations](joint_ablation/README.txt) and
[follow-up](joint_followup/README.txt).

**Program-grouped stability check — outer development assessment, not test**

Three outer folds were formed from the original train+val programs. Each outer
training portion had a separate 10% program holdout for early stopping and F1
thresholds. All 12 runs (2 models ×2 seeds ×3 folds) were retained. Outer labels did
not select checkpoints or settings. Ensembles here average **two** models:

| Outer fold | 17-joint AP | 13-joint AP |
|---|---:|---:|
| 0 | 0.418 | 0.354 |
| 1 | 0.375 | 0.406 |
| 2 | 0.342 | 0.389 |
| Macro mean | 0.378 | 0.383 |

13 joints won 2/3 ensemble folds but lost substantially in one; average gain was
only 0.0049. Mean individual-seed AP across folds was 0.367 vs 0.358. We therefore
did not establish stable superiority over 17 joints. Each fold trains on fewer
clips than the original split, so absolute AP is not comparable to the original
five-model Val AP 0.640. Development data had already informed feature design;
this is not a completely new blind evaluation. No significance claim is made.
Details: [grouped results](joint_followup/report/index.html).

**CTR-GCN diagnostics — original-split validation only, seeds 0/1**

| Model | Mean Val AP ± std | Ensemble Val AP |
|---|---:|---:|
| Matched Oscar TCN | 0.592 ± 0.012 | 0.588 |
| Original CTR-GCN (64 channels) | 0.408 ± 0.029 | 0.479 |
| CTR-GCN, Xavier classifier (64 channels) | 0.487 ± 0.006 | 0.503 |
| CTR-GCN, Xavier classifier (32 channels) | 0.428 ± 0.006 | 0.462 |
| CTR-GCN, Xavier64 + masked relation means | 0.443 ± 0.044 | 0.449 |

We adapted the official core to 17 COCO joints, one person, binary output and
masked final pooling. Xavier head initialization improved both pilot seeds, but
still did not match TCN. Shrinking width and masking temporal graph-relation
means did not improve the Xavier reference's mean AP. These are two-seed
exploratory results, not a five-seed Test comparison. Some GPU allocations
differed (A40, RTX3090, A5500), so small changes are not clean causal evidence.

A frozen-weight padding diagnostic appended 32/64 zero frames with zero masks.
At +64 frames, average absolute probability drift was 0.04524 for Xavier CTR and
0.00000746 with masked relation means, using the SAME old Xavier checkpoints;
TCN drift was 0.000271. This reduced structural sensitivity, not classification
error. Fresh masked-model training still had lower Val AP. BatchNorm and temporal
boundary effects were not removed. No claim that padding caused the full deficit.

Training curves also show a substantial late train/val gap: masked seeds 0/1
ended at train/val AP 0.911/0.276 and 0.959/0.347. Reported model scores use earlier
Val-selected checkpoints (epochs 6/13), not those last epochs. The curves do not
identify a unique cause. Failed missing-dependency launches are archived as setup
failures, not scored experiments. No CTR Test score or five-seed claim is added.
Details: [CTR report](ctrgcn_studies/index.html) and
[audited raw records](ctrgcn_studies/audited_summary.json).

## How we got to the final joints

Same TCN each time, files in `dataset/ours/ablation/`. Results: `results/cmp/` (`tcn_<joints file>.json` and `log_<joints file>.txt` per joints file, 3 seeds; the summary is in `tcn_compare_log.txt`; `tcn5_*.json` = the 5-seed manual-fix comparison).

- **2D: the pose model mattered most.** YOLO11x-pose 0.353 → filling YOLO's missing frames with other models 0.354 (no change)
  → RTMPose-x on every frame 0.381. Better joints on every frame helped more than filling gaps.
- **Manual fixes: no significant change.** RTMPose 0.388 → RTMPose + our fixes 0.403 (5 seeds; higher in 4 of 5, paired t-test p ≈ 0.38).
  Only ~2% of training clips were edited and test clips were not, so a big change wasn't expected.
- **3D: it has to come from the image.** FineFS 3D (lifted from 2D) 0.360, about the same as 2D YOLO, with the lowest ROC-AUC (0.722),
  like the front/back problem in pilot 1. SAM 3D Body, which looks at the image, 0.393.

## Fine-tuning RTMPose-x

**Can a complete skeleton still be wrong?** In frame 83 of the triple flip `s1032_element1`, RTMPose-x placed every joint in the stands. We labeled the 16 visible joints on the skater. The images show a training example and its manual correction.

| Pretrained prediction | Manual training labels |
|:---:|:---:|
| ![All 17 predicted joints are in the stands.](pose_ft80/pretrained.png) | ![The 16 visible joints marked on the skater.](pose_ft80/manual.png) |

### How much did the pose estimates improve?

We reserved six of the original 42 reviewed clips for validation and added 44 clips to the other 36 for training. Two programs (`s232` and `s1151`) contributed different jumps to training and validation. The eight test clips came from seven separate programs held out of both.

| Pose split | Clips | Frames | Labeled joints |
|---|---:|---:|---:|
| Training | 80 | 2,646 | 34,813 |
| Validation | 6 | 247 | 3,244 |
| Test | 8 | 371 | 4,938 |

For three partially reviewed frames, we used only the 19 points that reviewers checked or edited. We swapped the left and right shoulder, elbow and wrist labels in frames 96 and 97 of `s528_element5`. We kept the coordinates fixed.

We trained RTMPose-x for 30 epochs with AdamW, a peak learning rate of `3e-5`, batch size 16 and seed 0. Epoch 17 had the lowest mean validation error. We evaluated both pose models on the same frames and tracking boxes. PCK@0.05 counts a joint as correct when its error is below 5% of the longer side of the skater's box.

| RTMPose-x | PCK@0.05 ↑ | PCK@0.10 ↑ | Mean error ↓ | Median error ↓ |
|---|---:|---:|---:|---:|
| Pretrained | 54.4% | 64.7% | 91.40 px | 12.52 px |
| Fine-tuned | 59.8% | 69.8% | 87.04 px | 10.54 px |

[Pose split](../dataset/ours/pose_ft80/pose_split.csv) · [Training log](pose_ft80/epochs.csv) · [Pose evaluation](pose_ft80/pose.txt)

### Did better joint positions help the classifiers?

We generated automatic 2D predictions on all 2,934 solo jumps. After filtering invalid jumps and excluding 25 validation jumps, we used 2,064 training jumps, 213 validation jumps and 555 test jumps. Of the test jumps, 92 were under-rotated. We excluded 21 validation jumps from five programs used to train or select the pose model and four more from `s1020` to keep the validation set fixed across runs.

We ran seeds 0–4. For each run we chose the checkpoint with the highest validation AP and the threshold with the highest validation F1. The table reports means across seeds and the population standard deviation for test AP.

| Pose input | Classifier | Validation AP | Test AP | ROC-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pretrained | TCN | 0.5648 | 0.3821 ± 0.0254 | 0.7493 | 0.4704 | 0.4022 | 0.4326 |
| Fine-tuned | TCN | 0.5702 | 0.3980 ± 0.0138 | 0.7595 | 0.4925 | 0.3457 | 0.4009 |
| Fine-tuned | BiGRU | 0.5249 | **0.4281 ± 0.0152** | 0.7582 | 0.4925 | 0.4565 | **0.4732** |
| Fine-tuned | ST-GCN++ | **0.5740** | 0.4231 ± 0.0089 | **0.7641** | 0.4804 | 0.4130 | 0.4381 |

**Effect of pose fine-tuning.** With the classifier held fixed, TCN test AP increased by 0.0159 on average. It increased for seeds 1–4 and decreased for seed 0. Recall and F1 fell at the selected thresholds.

**Choice of classifier.** BiGRU led on test AP and F1, while ST-GCN++ led on validation AP. We ran both only on the fine-tuned inputs in this comparison, so we cannot estimate how much either gained from fine-tuning. We had already examined the test set in earlier experiments and treated these results as exploratory.

[Scores for each seed](pose_ft80/scores.csv) · [Jump split](../dataset/ours/pose_ft80/jump_split.json) · [Reproduce the experiment](../scripts/pose_ft/README.md) · [Back to the summary](../README.md#after-the-presentation)
