# Can one camera judge figure-skating jump under-rotation like the official ISU panel?

CSCI 2470 Deep Learning final project (Brown, Fall 2026)

## File structure

<pre>
dataset/
  original/                 straight from FineFS (not changed by us)
    annotation/             one JSON per program: element names, times, judges' marks (where our labels come from)
    skeleton/               FineFS 3D joints, too big for GitHub -&gt; <a href="https://drive.google.com/file/d/1v-k0SxQs2LBYuICDaYie9HdEltpW9rYk/view">Google Drive</a> (829 MB)
    video_features/         FineFS VST features, too big for GitHub -&gt; <a href="https://drive.google.com/file/d/1xfPPf4zhbEW3GConVb7DJKQflU5feQ1g/view">Google Drive</a> (848 MB)
    video/                  the 1,167 program videos, too big -&gt; <a href="https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg">百度网盘</a> (extract code hri6, ~41 GB)
  ours/                     made by us (cut only the jump parts out of the full videos, then extracted joints from them)
    clips.csv               one row per solo jump: name, split, jump, rotations, judges' mark, label, invalid
    <b>joints_25fps_final.npz</b>  <b>final 2D joints: use this for training</b> (RTMPose-x on every frame + our manual fixes)
    <b>joints3d_sam3db.npz</b>     <b>final 3D joints</b> (SAM 3D Body)
    ablation/               older joints files, only kept for the comparison table in <a href="#results-so-far">Results</a>
      joints_25fps.npz        2D, YOLO11x-pose (first version)
      joints_25fps_fixed.npz  2D, YOLO + Judy's pose recovery on the frames YOLO missed
      joints_25fps_rtm.npz    2D, RTMPose-x on every frame, before our manual fixes
      joints3d_finefs.npz     3D, the FineFS skeletons cut to our jump clips
pilots/                     the 4 pilots from section (b): code, Oscar jobs, results (see pilots/README.md)
scripts/
  data/                     build the training data
    make_clips_finefs.py    cut each solo jump out of the FineFS program videos -&gt; clips + clips.csv
    extract_joints.py       YOLO11x-pose on every frame, follow the skater -&gt; one .npz per clip (also gives the skater box)
    extract_rtmpose_all.py  RTMPose-x on every frame inside that skater box
    extract_3d_sam3db.py    SAM 3D Body on every frame inside that skater box
    pack_*.py               pack the per-clip .npz files into one file in dataset/ours/
    dataset.py              load_dataset("train" / "test", joints=...) -&gt; list of {kpts, label, ...}
  models/
    common.py               shared by every model: input format, train/val split, threshold, metrics, baselines
    tcn.py                  TCN (temporal convolution) baseline
    tcn_plus.py             TCN + optional extra inputs, 2D+3D input, seed ensemble, per-clip predictions
slurm/                      job files for Oscar
  env.sh                    load Python + venv (edit for your account)
  cut_all.sh                cut all solo jumps
  joints_all.sh             YOLO 2D joints for all clips
  rtmpose_all.sh            RTMPose-x 2D joints for all clips
  sam3d_all.sh              SAM 3D Body 3D joints for all clips
  tcn_compare.sh            same TCN on every joints file (the comparison table below)
requirements.txt
</pre>

Want the original FineFS files? Links are in [dataset/original/README.md](dataset/original/README.md).

## (a) Task and data

**Data: FineFS.** 1,167 programs from ISU competitions (25 fps broadcast videos). For each program we get:
- the video
- each element's name and time (e.g. 3Lz at 1:25–1:27)
- the judges' under-rotation mark for each jump: `q` = a quarter short, `<` = between a quarter and a half short, `<<` = half a turn or more short
- 3D joints that FineFS estimated from the video

**Task.** Input: one jump clip (takeoff to landing). Output: ok / `q` / `<` / `<<`, and we compare it with the judges' mark.

## (b) Pilots

Code, results and details: [pilots/README.md](pilots/README.md)

FineFS has 2,934 solo jumps, but for the pilots we only used **200** to quickly see what works.

1. **Just read the rotation straight from the 3D joints FineFS gives us?** Most of the air rotation was missing, and the body sometimes flipped front/back in one frame.
   → **(A) front/back confusion**: 3D from one camera can't tell front from back.
2. **Count shoulder flips in 2D** (one flip = half a turn). 45% overall, but only 13% on quads. Faster jumps were worse.
   → **(B) not enough frames**? At 25 fps the skater turns too much between two frames.
3. **Add frames with simple interpolation (ffmpeg, 100 fps).** Fast jumps got better, so frames do matter. But slow jumps got worse because of blurry in-between frames.
4. **Add frames with AI interpolation (RIFE, 100 fps).** Quads 13→30%, overall 45→51%. But some jumps still failed: tight air position, blur, or back/side view.
   → **(C) body direction not visible**

So (B) gets better with more frames, but (A) and (C) come from having only one camera.

## (c) Why

ISU is testing an AI system with six cameras. The app OOFSkate uses one camera (it was even on NBC's Olympic coverage), but its model and accuracy aren't public. We want to see how far one camera can really go.

## Dataset for training

This is the data we made for training, in `dataset/ours/`.
We took every solo jump in FineFS (2,934), cut it out of the full video (1 s before and after),
and got the joints on every frame. So each jump = a sequence of joints (input) + the judges' mark (answer).

**Use these two files** (the files in `ablation/` are only for the comparison table):

| File | What | Per frame |
|---|---|---|
| `joints_25fps_final.npz` | **2D.** RTMPose-x on every frame, inside the skater box from YOLO. Then we fixed 1,845 frames of 42 **train** clips by hand | 17 COCO joints: x, y (pixels), confidence |
| `joints3d_sam3db.npz` | **3D.** SAM 3D Body on every frame, same skater box | the same 17 joints in the same order: x, y, z (metres, camera space, y points down) |

How to load it:

```python
import sys; sys.path.insert(0, "scripts/data")
from dataset import load_dataset
train, test = load_dataset("train"), load_dataset("test")     # final 2D: 2,302 / 555 jumps ('*' jumps dropped)
train3d = load_dataset("train", joints="joints3d_sam3db.npz")  # final 3D
x, y = train[0]["kpts"], train[0]["label"]                     # (frames, 17, 3), 'ok' / 'q' / '<' / '<<'
```

- `kpts`: raw values, NaN if no person found (or, in the final 2D file, a joint we marked as not visible). Normalize it yourself (e.g. by hip center and torso length), or use `make_arrays()` in `scripts/models/common.py`.
- `joints_25fps_final.npz` also has `source` (same shape as the joints): 0 = RTMPose, 1 = placed by us, 2 = we marked it not visible or couldn't tell left from right (both are NaN).
- `label`: ok 2,517 / `<` 279 / `q` 71 / `<<` 67. Only ~14% are under-rotated, so accuracy alone is misleading. Our main number is **PR-AUC** for "under-rotated" (any of `q`, `<`, `<<`).
- `split`: we couldn't find FineFS's official split, so we made one with the same counts (933 / 234 programs), split **by program**, seed 2470. Please always use this so we all test on the same jumps.
- `clips.csv` columns: `name, sample, split, start, end, pad, jump, rotations, mark, label, invalid` (`invalid` = 1 is a `*` jump).
- Older files in `ablation/` load the same way, just by file name: `load_dataset("train", joints="joints_25fps_rtm.npz")`.
- Want to watch the jumps? Our cut clips (2,934, full quality, 3.9 GB) are in Google Drive `2470 team project/skate/clips`.

If you want to make it again yourself (on Oscar):
```bash
mkdir -p logs
sbatch slurm/cut_all.sh               # cut every solo jump (1 s padding) -> ~/skate/data/clips + clips.csv
sbatch slurm/joints_all.sh            # YOLO joints + skater box -> ~/skate/data/joints/<name>.npz
python scripts/data/pack_joints.py    # -> dataset/ours/ablation/joints_25fps.npz + dataset/ours/clips.csv
sbatch slurm/rtmpose_all.sh           # RTMPose-x joints -> ~/skate/data/joints_rtm/  (then pack, see the file)
sbatch slurm/sam3d_all.sh             # SAM 3D Body -> ~/skate/data/joints3d_sam3db/
python scripts/data/pack_sam3d.py     # -> dataset/ours/joints3d_sam3db.npz
```
The manual fixes were made with our review tool and can't be re-run automatically.

## Results so far

Test set, 555 jumps (~17% under-rotated). **PR-AUC** is the main number (under-rotated = positive).
Every model uses the same split, input format and metrics (`scripts/models/common.py`).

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

2D and 3D are within noise of each other (0.009 apart, std 0.020). F1 uses a threshold picked on validation and moves a lot between seeds.

For 3D TCN+, we screened metadata, velocity, and angle features, then evaluated angles-only over 5 seeds. Attention pooling and lower-learning-rate pilots did not improve validation performance. The matched plain 3D TCN baseline in this run achieved 0.374 ± 0.016 PR-AUC (ensemble 0.382), so the angles improvement was small. Predictions are in `results/preds/tcn_plus_3d_angles.csv`.

The matched baseline differs from the earlier 0.402 result above; exact clip identities, validation splits, and run versions should be checked before comparing those runs directly.

For BiGRU (run on an Oscar GPU), we tried six settings (hidden size, layers, dropout, learning rate) with 3 seeds each on validation only and kept the best: one GRU layer for 2D, the base setting (two layers) for 3D. A plain TCN run in the same job on the same clips gave 0.400 ± 0.021 (2D) and 0.387 ± 0.015 (3D). So BiGRU is clearly better on 3D (+0.077, Welch t-test over seeds p = 0.006) but only within noise on 2D (+0.015, p = 0.28). The t-test counts seed noise only, not test-set noise. Details: [notes](results/bigru/notes.md). Predictions: `results/preds/bigru_2d.csv`, `results/preds/bigru_3d.csv`.

**Finer labels (BiGRU).** The marks say how much rotation was missing (q < `<` < `<<`), but every model above trains on ok vs under-rotated. We trained BiGRU on the level instead (an ordinal target, or the binary target plus an ordinal head), with the same clips and 5 seeds, against a binary run in the same job. No variant beat the binary target (test PR-AUC −0.006 to −0.019, all within noise). More telling: even the model trained on the levels gives q, `<` and `<<` jumps the same score (rank correlation between level and score 0.00), so a downgrade (half a turn or more missing) is no easier to catch than a q. The joints seem to show that a landing went wrong, but not how much rotation was missing, which points at what 17 joints at 25 fps can show rather than at the number of examples. Details: [notes](results/bigru_labels/notes.md).

**ST-GCN++ ablations — 2D, 5 seeds each, settings picked on val**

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

Details: [notes](results/stgcn/notes.md) and [training curves](results/stgcn/training_curves.png).

### Additional development experiments (after the initial 3D TCN submission)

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
Details: [fusion records](results/fusion_2d3d/notes.txt).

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
was enabled. Details: [joint ablations](results/joint_ablation/README.txt) and
[follow-up](results/joint_followup/README.txt).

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
Details: [grouped results](results/joint_followup/report/index.html).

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
Details: [CTR report](results/ctrgcn_studies/index.html) and
[audited raw records](results/ctrgcn_studies/audited_summary.json).

**How we got to the final joints** (same TCN each time, files in `dataset/ours/ablation/`)

- **2D: the pose model mattered most.** YOLO11x-pose 0.353 → filling YOLO's missing frames with other models 0.354 (no change)
  → RTMPose-x on every frame 0.381. Better joints on every frame helped more than filling gaps.
- **Manual fixes: no significant change.** RTMPose 0.388 → RTMPose + our fixes 0.403 (5 seeds; higher in 4 of 5, paired t-test p ≈ 0.38).
  Only ~2% of training clips were edited and test clips were not, so a big change wasn't expected.
- **3D: it has to come from the image.** FineFS 3D (lifted from 2D) 0.360, about the same as 2D YOLO, with the lowest ROC-AUC (0.722),
  like the front/back problem in pilot 1. SAM 3D Body, which looks at the image, 0.393.
