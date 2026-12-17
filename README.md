# Can one camera judge figure-skating jump under-rotation like the official ISU panel?

CSCI 2470 Deep Learning final project (Brown, Fall 2026)

## File structure

For the [80-clip RTMPose-x experiment](#after-the-presentation), start with the [run instructions](scripts/pose_ft/README.md), [reviewed labels and splits](dataset/ours/pose_ft80/) or [results](results/README.md#fine-tuning-rtmpose-x).

<pre>
dataset/
  original/                 straight from FineFS (not changed by us)
    annotation/             one JSON per program: element names, times, judges' marks (where our labels come from)
    skeleton/               FineFS 3D joints, too big for GitHub -&gt; <a href="https://drive.google.com/file/d/1v-k0SxQs2LBYuICDaYie9HdEltpW9rYk/view">Google Drive</a> (829 MB)
    video_features/         FineFS VST features, too big for GitHub -&gt; <a href="https://drive.google.com/file/d/1xfPPf4zhbEW3GConVb7DJKQflU5feQ1g/view">Google Drive</a> (848 MB)
    video/                  the 1,167 program videos, too big -&gt; <a href="https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg">百度网盘</a> (extract code hri6, ~41 GB)
  ours/                     made by us (cut only the jump parts out of the full videos, then extracted joints from them)
    clips.csv               one row per solo jump: name, split, jump, rotations, judges' mark, label, invalid
    <b>joints_25fps_final.npz</b>  <b>main 2D experiments</b> (pretrained RTMPose-x with manual edits on 42 clips)
    <b>joints3d_sam3db.npz</b>     <b>final 3D joints</b> (SAM 3D Body)
    clips_combos.csv        one row per jump combination in the train programs (extra training data)
    joints3d_sam3db_combos.npz  3D joints for those combinations (SAM 3D Body)
    joints3d_sam3db_feet.npz, joints3d_sam3db_combos_feet.npz   the same two files with 6 foot joints added (23 joints)
    <a href="dataset/ours/pose_ft80/">pose_ft80/</a>              reviewed 2D labels and splits for the follow-up experiment
      <a href="dataset/ours/pose_ft80/labels.jsonl">labels.jsonl</a>          17 joint entries per frame, with null for ignored joints
      <a href="dataset/ours/pose_ft80/pose_split.csv">pose_split.csv</a>        80 training clips (2,646 frames), 6 validation clips and 8 test clips
      <a href="dataset/ours/pose_ft80/jump_split.json">jump_split.json</a>       classifier splits (2,064 train, 213 validation, 555 test) and seeds
    ablation/               earlier joint predictions used as baselines in <a href="#results">Results</a>
      joints_25fps.npz        2D, YOLO11x-pose (first version)
      joints_25fps_fixed.npz  2D, YOLO + Judy's pose recovery on the frames YOLO missed
      joints_25fps_rtm.npz  pretrained RTMPose-x predictions for the TCN baseline before fine-tuning
      joints3d_finefs.npz     3D, the FineFS skeletons cut to our jump clips
pilots/                     the 4 pilots from section (b): code, Oscar jobs, results (see pilots/README.md)
scripts/
  data/                     build the training data
    make_clips_finefs.py    cut each solo jump out of the FineFS program videos -&gt; clips + clips.csv
    make_clips_combos.py    cut each jump combination out of the train programs -&gt; clips + clips_combos.csv
    split_combos.py         cut a combination into its single jumps (tried, not used in the end)
    pack_sam3d_feet.py      pack the 3D joints again with the feet (17 + 6 joints), or with all 70 (--all)
    extract_joints.py       YOLO11x-pose on every frame, follow the skater -&gt; one .npz per clip (also gives the skater box)
    extract_rtmpose_all.py  run pretrained or fine-tuned RTMPose-x inside the same tracking boxes
    pack_joints.py          combine the 2D predictions for all 2,934 solo jumps into one NPZ file
    extract_3d_sam3db.py    SAM 3D Body on every frame inside that skater box
    pack_*.py               pack the per-clip .npz files into one file in dataset/ours/
    rife_landing.py         cut 1 s around the landing of every solo jump and make it 100 fps with RIFE
    extract_3d_landing.py   SAM 3D Body on those frames (pack_landing.py packs them)
    extract_img_landing.py  ResNet-50 image features of the landing (whole skater and legs)
    turn_check.py           count the turns from the 3D joints at 25 and at 50 fps
    dataset.py              load_dataset("train" / "test", joints=...) -&gt; list of {kpts, label, ...}
  <a href="scripts/pose_ft/">pose_ft/</a>                  2D pose fine-tuning after the presentation
    <a href="scripts/pose_ft/README.md">README.md</a>               setup, training, extraction and evaluation commands
    <a href="scripts/pose_ft/train.py">train.py</a>                fine-tune RTMPose-x on 80 clips, evaluate joint accuracy and export ONNX
    <a href="scripts/pose_ft/compare.py">compare.py</a>              compare TCN before and after fine-tuning, then run BiGRU and ST-GCN++
    <a href="scripts/pose_ft/networks.py">networks.py</a>             BiGRU and ST-GCN++ variants used in this experiment
  models/
    common.py               shared by every model: input format, train/val split, threshold, metrics, baselines
    <a href="scripts/models/tcn.py">tcn.py</a>                  TCN baseline shared by the main experiments and the fine-tuning study
    tcn_plus.py             TCN + optional extra inputs, 2D+3D input, seed ensemble, per-clip predictions
    bigru.py                BiGRU (bigru_sweep.py: settings, bigru_labels.py: finer labels, bigru_augment.py: augmentation)
    stgcn.py                ST-GCN++
    learning_curve.py       BiGRU on 25 / 50 / 75 / 100% of the training programs
    <b>bigru_combos.py</b>         <b>final model</b>: BiGRU trained on solo jumps + jump combinations, against solo jumps only
    where_looks.py          hide one part of the jump at a time to see which part the final model uses
    score_vs_goe.py         compare the final model's scores with the judges' execution score
    bigru_hardneg.py        bigger loss weight on fully rotated jumps that went wrong (did not help)
    bigru_feet.py           17 joints against 17 joints + feet (and all 70 joints)
    bigru_fps.py            25 fps against 50 fps (RIFE) against 25 fps stretched, on the landing window
    bigru_img.py            joints against joints + the landing picture
    vst_probe.py            the FineFS video features (Video Swin), alone and added to the joints model
slurm/                      job files for Oscar
  env.sh                    load Python + venv (edit for your account)
  cut_all.sh                cut all solo jumps
  joints_all.sh             YOLO 2D joints for all clips
  rtmpose_all.sh            RTMPose-x 2D joints for all clips
  sam3d_all.sh              SAM 3D Body 3D joints for all clips
  combos_all.sh             cut the jump combinations and get their 3D joints (starts combos_sam3d.sh)
  tcn_compare.sh            same TCN on every joints file (the comparison table below)
  land100_all.sh, land100_sam3d.sh   RIFE landing windows and their 3D joints (flight100_*.sh: first half of the flight)
  after_50fps.sh            pack the landing joints, turn_check.py and bigru_fps.py
  img_land.sh               landing image features and bigru_img.py
results/                    numbers and predictions of every experiment; <a href="results/README.md">results/README.md</a> has the full tables and notes
  <a href="results/pose_ft80/">pose_ft80/</a>                results of the 80-clip RTMPose-x experiment
    <a href="results/pose_ft80/epochs.csv">epochs.csv</a>              training loss and validation metrics for each of 30 epochs
    <a href="results/pose_ft80/pose.txt">pose.txt</a>                PCK and pixel errors before and after fine-tuning
    <a href="results/pose_ft80/scores.csv">scores.csv</a>              20 classifier runs across four conditions and five seeds
    <a href="results/pose_ft80/pretrained.png">pretrained.png</a>          predicted joints in the stands (s1032, element 1, frame 83)
    <a href="results/pose_ft80/manual.png">manual.png</a>              16 visible joints labeled by hand on the same frame
requirements.txt            main dependencies, with extra pose packages in <a href="scripts/pose_ft/README.md">the run instructions</a>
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

**Use these two files** for the main experiments:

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

## Results

We report average precision (AP, called PR-AUC in our code) on the same 555 test jumps, with under-rotated jumps as positives. Unless noted, we report the mean ± standard deviation over five seeds. Step 1 measures turn-count accuracy. The [follow-up after the presentation](#after-the-presentation) also measures 2D joint accuracy. See **[results/README.md](results/README.md)** for the full tables and notes.

### 1. Can we just count the turns?
Pilot on 200 jumps, simple rules, no training ([pilots](pilots/README.md)).

| What we tried | What happened | Result |
|---|---|---|
| Count turns from the joints | Right for 45% of jumps, only 13% of quads | Too few frames |
| Add frames (ffmpeg, RIFE) | 45% → 51%, quads 13% → 30% | Small gain |

### 2. Build the training data
Rules were not enough, so we got joints for all 2,934 solo jumps to train a model. Details: [how we got to the final joints](results/README.md#how-we-got-to-the-final-joints).

| What we tried | What happened | Result |
|---|---|---|
| 2D joints: YOLO → RTMPose | A better pose model helped most (0.35 → 0.38) | **Final 2D** |
| 3D joints: FineFS → SAM 3D Body | 3D that looks at the image is better (0.36 → 0.39) | **Final 3D** |

### 3. Which model is best?
Same data and the same test jumps for every model. Details: [baselines and models](results/README.md#baselines-and-models), [ST-GCN++ ablations](results/README.md#st-gcn-ablations-2d-5-seeds-each-settings-picked-on-val).

| Model | 2D joints | 3D joints |
|---|---|---|
| always ok (baseline) | 0.166 | |
| jump-type prior (baseline) | 0.233 | |
| TCN | 0.393 ± 0.020 | 0.402 ± 0.020 |
| ST-GCN++ | 0.414 ± 0.039 | 0.437 ± 0.034 |
| BiGRU | 0.415 ± 0.016 | **0.464 ± 0.033** |

Bigger or mixed models (CTR-GCN, 2D+3D fusion, 13 joints) gave no gain ([details](results/README.md#additional-development-experiments-after-the-initial-3d-tcn-submission)). We continue with **BiGRU on 3D**.

### 4. Why does every model stop around 0.46, and can we fix it?

<pre>
Why does every model stop around 0.46?
 │
 ├─ Guess A: too few under-rotated examples     ✓ true: more data, higher score
 │    ├→ augmentation                           ✗ no gain
 │    ├→ finer labels (q, &lt;, &lt;&lt;)                ✗ no gain: q, &lt; and &lt;&lt; get the same score ┐
 │    └→ <b>add jump combinations as new data</b>      ✓ 0.45 → 0.53  = FINAL MODEL            │
 │                                                                                      │
 └─ Guess B: the joints don't show the rotation ✓ true: it cannot read the rotation ◄───┘
      │
      └─ So what does the model look at?
           ├→ hide one part of the jump         → only the landing matters
           └→ compare with the judges' GOE      → it calls a bad jump "under-rotated"
                │                                 (29 of 31 false alarms)
                │
                └─ Can we fix that?
                     ├→ 1. change the training (loss weights)    ✗ worse, 0.47 → 0.35
                     ├→ 2. change the input: all 70 joints       ✗ no gain, 0.48 → 0.47
                     │                       <b>only the feet</b>       ✓ small gain, 0.48 → 0.52
                     ├→ 3. change the input: more frames (50 fps) ✗ +0.03, same as just a longer sequence
                     ├→ 4. add a picture of the landing          ✗ worse, 0.46 → 0.42 (whole skater), 0.40 (legs)
                     └→ 5. add the FineFS video features (VST)   ✗ worse, 0.52 → 0.44
</pre>

- **Guess A.** Only about 290 of the 2,063 training jumps are under-rotated, so maybe the model has not seen enough of them. We checked by training on 25% to 100% of the data, and the score is still rising at 100%. Changing the jumps we already have (augmentation) or using more detailed labels did not help. New real examples did: the jump combinations.
- **Guess B.** Maybe 17 joints at 25 fps just don't show how much the skater turned. When we trained the model on how much rotation is missing, it still gave q, `<` and `<<` the same score. So it does not read the rotation.
- **What the model looks at instead.** Two experiments on the final model, without training again:
    1. *Hide one part of the jump.* The score only drops when the landing is hidden, so the model decides from the landing.
    2. *Compare with the judges' execution score (GOE).* The judges mark two things separately: under-rotation, and how well the jump was done (GOE). So for them a fall is not the same as an under-rotation. A jump can be fully rotated and still get a low GOE. Our model cannot make this difference. When a jump went wrong (low GOE), it calls the jump under-rotated even if it was fully rotated: 29 of its 31 false alarms are such jumps. And among the jumps that went wrong, it can hardly tell which ones are really under-rotated (ROC-AUC 0.64, against 0.84 over all jumps).
- **Can we fix that?** The model should tell "under-rotated" from "a jump that went wrong". Five ways:
    1. *Change the training.* We gave a bigger loss weight to the fully rotated jumps that went wrong, so the model would learn not to flag them. It got worse (0.47 → 0.39 → 0.35): the model just stopped flagging all failed jumps, also the really under-rotated ones. So the problem is not the training. The joints don't show the difference.
    2. *Change the input: more joints.* SAM 3D Body gives 70 joints and we only used 17. All 70 gave no gain (most of them are fingers). Only the feet (toes and heels) gave a small gain, 0.48 → 0.52. That fits: the model looks at the landing, and the judges look at where the blade points there. But the "bad jump" confusion is still there.
    3. *Change the input: more frames.* In our pilot, more frames helped the rule-based counter. So we cut 1 second (end of the flight + landing) out of every solo jump, made it 100 fps with RIFE and got 3D joints on the new frames. 50 fps gave +0.025 (ensemble 0.444 → 0.470, CI −0.002 to +0.057). But the same 25 fps joints just stretched to the longer length, with no new information, also gave +0.015. With the feet the stretched version even gained more than 50 fps (+0.046 against +0.031). So the small gain comes from the longer sequence, not from the RIFE frames. Counting the turns from the joints does not get better at 50 fps either: the count follows the planned rotations with a correlation of only 0.25–0.30 at 25 fps and 0.22–0.28 at 50 fps.
    4. *Add a picture of the landing.* The joints stop at the ankle and do not show the blade on the ice, so we gave the model ResNet-50 features (ImageNet, not trained by us) of the same 1-second window, either of the whole skater or of a crop of the legs (feet about 2x bigger). Both were worse than the joints alone: ensemble 0.456 → 0.418 (whole skater) and 0.400 (legs). Solo jumps only, so compare inside this table.
    5. *Add the FineFS video features.* FineFS gives Video Swin Transformer features, one vector for about every second of the program. Alone they give 0.29; added to the joints model they make it worse, 0.517 → 0.438 (CI −0.156 to +0.008).

**Do the two things that worked also work for the other models?** 3D joints, test PR-AUC, mean ± std over 5 seeds (ensemble in brackets). Empty cells are still running.

| Model | Solo jumps only | + jump combinations | + jump combinations + feet (23 joints) |
|---|---|---|---|
| TCN | 0.389 ± 0.013 (0.399) | 0.408 ± 0.014 (0.423) | 0.463 ± 0.014 (0.499) |
| ST-GCN++ | 0.437 ± 0.034 (0.492) | | |
| BiGRU | 0.440 ± 0.024 (0.445) | 0.497 ± 0.021 (0.528) | 0.490 ± 0.026 (0.517) * |
| BiGRU, second run to double-check | 0.440 ± 0.025 (0.431) | 0.473 ± 0.035 (0.500) | 0.473 ± 0.032 (0.500) † |

**TCN follow-up.** We reran all three settings with seeds 0–4 and the same train/val/test split. The solo-only score here is the matched rerun, so it differs from the earlier 0.402. Adding combinations increased ensemble AP by 0.025, but the 95% program-bootstrap CI includes zero (−0.011 to +0.050). Adding the six foot joints gave a larger gain of 0.076 (CI +0.039 to +0.118). Among low-GOE jumps, ROC-AUC improved from 0.532 to 0.612. At the val-selected thresholds, false alarms fell from 43 to 25, but detected under-rotated jumps also fell from 44 to 33, so the “bad landing” confusion remains. These intervals are conditional on the fitted ensembles and the repeatedly viewed test set.

\* From `bigru_feet.py` with 10 seeds. Its own run without the feet gives 0.467 ± 0.052 (0.478), so the feet add +0.04 there.

† Second run of the same two scripts (`bigru_combos.py`, `bigru_feet.py`) on another Oscar account and other GPUs (Quadro RTX 6000, L40S), seeds 0–4. The combinations hold up: ensemble +0.068 (95% CI +0.029 to +0.107, bootstrap over test jumps). The feet don't repeat: `bigru_feet.py`'s own 17-joint run here gives 0.479 ± 0.033 (0.509), so the feet change the ensemble by −0.009 (CI −0.063 to +0.045). A third run with 20 seeds also shows no clear gain from the feet: +0.002 (CI −0.035 to +0.036). For BiGRU the feet effect is within run-to-run noise. Files: `results/combos_check/`, `results/feet_check/`, `results/feet20/`.

Files: `joints3d_sam3db_combos.npz` (combinations), `joints3d_sam3db_feet.npz` and `joints3d_sam3db_combos_feet.npz` (with the feet). Joints 0–16 are the usual 17; 17–19 are left big toe, small toe, heel; 20–22 are the same for the right foot.

Details: [guess A](results/README.md#guess-a-too-few-examples) · [finer labels](results/README.md#finer-labels) · [what the model looks at](results/README.md#guess-b-what-the-model-looks-at) · [trying to fix B](results/README.md#trying-to-fix-b)

### After the presentation

**Would better 2D joint positions help us detect under-rotation?**

We completed the fine-tuning experiment we proposed as future work in our presentation.

While reviewing the videos, we often found that the pose predicted by RTMPose-x differed substantially from the skater’s actual pose, even when all 17 joints were marked as detected. In one frame, RTMPose-x placed all 17 joints in the stands. Our existing check for missing values could not catch these errors because every joint had coordinates.

We fine-tuned RTMPose-x using our manual corrections from **80 clips (2,646 frames)** and used the updated model to re-estimate 2D poses for all 2,934 solo jumps.

| 2D pose model | PCK@0.05 ↑ | Median joint error ↓ | TCN test AP ↑ |
|---|---:|---:|---:|
| Pretrained RTMPose-x | 54.4% | 12.52 px | 0.3821 ± 0.0254 |
| Fine-tuned RTMPose-x | **59.8%** | **10.54 px** | **0.3980 ± 0.0138** |

The TCN ranked under-rotated jumps higher on average, with AP gains in four of five seeds. At the thresholds we chose on validation data, however, recall fell from 40.2% to 34.6%.

With the same fine-tuned joints, BiGRU had the highest test AP (0.4281) and ST-GCN++ had the highest validation AP (0.5740). Only TCN had a matched pretrained baseline. We kept the 3D BiGRU trained with jump combinations as our final model.

[Example and full results](results/README.md#fine-tuning-rtmpose-x) · [Code and reproduction steps](scripts/pose_ft/README.md)
