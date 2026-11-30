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
slurm/                      job files for Oscar (Brown's cluster): run them with sbatch. Not needed on your own computer or Colab
  env.sh                    load Python + venv (edit for your account)
  cut_all.sh                cut all solo jumps
  joints_all.sh             YOLO 2D joints for all clips
  rtmpose_all.sh            RTMPose-x 2D joints for all clips
  sam3d_all.sh              SAM 3D Body 3D joints for all clips
  tcn_compare.sh            same TCN on every joints file (the comparison table below)
  small_test_clips.sh       small (480p) test clips for quick viewing
requirements.txt
</pre>

Original vs. ours: the judges' marks, element times, videos and FineFS 3D skeletons are from FineFS.
We made the jump clips, all the joints files in `dataset/ours/`, the train/test split, and the `label` column.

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

## Next

Train deep learning models on the joint movement over the whole jump, and check if they still fail on (C)-type jumps.

- Data: all 2,934 solo jumps, final 2D and 3D joints at 25 fps (done, see below)
- Models: TCN (done), BiGRU, ST-GCN++
- Baselines: "always ok", "jump-type prior", and the pilot rule (re-scored on our test set)
- Optional: video features (VST / V-JEPA 2)

## Dataset for training

This is the data we made for training, in `dataset/ours/`.
We took every solo jump in FineFS (2,934), cut it out of the full video (1 s before and after),
and got the joints on every frame. So each jump = a sequence of joints (input) + the judges' mark (answer).

**Use these two files** (the files in `ablation/` are only for the comparison table):

| File | What | Per frame |
|---|---|---|
| `joints_25fps_final.npz` | **2D.** RTMPose-x on every frame, inside the skater box from YOLO. Then we fixed 1,845 frames of 42 **train** clips by hand (test clips were never edited) | 17 COCO joints: x, y (pixels), confidence |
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
| TCN+ | 3D SAM 3D Body | | | |
| BiGRU | 2D final | | | |
| ST-GCN++ | 2D final | | | |

2D and 3D are within noise of each other (0.009 apart, std 0.020). F1 uses a threshold picked on validation and moves a lot between seeds.

**How we got to the final joints** (same TCN each time, files in `dataset/ours/ablation/`)

- **2D: the pose model mattered most.** YOLO11x-pose 0.353 → filling YOLO's missing frames with other models 0.354 (no change)
  → RTMPose-x on every frame 0.381. Better joints on every frame helped more than filling gaps.
- **Manual fixes: no significant change.** RTMPose 0.388 → RTMPose + our fixes 0.403 (5 seeds; higher in 4 of 5, paired t-test p ≈ 0.38).
  Only ~2% of training clips were edited and test clips were not, so a big change wasn't expected.
- **3D: it has to come from the image.** FineFS 3D (lifted from 2D) 0.360, about the same as 2D YOLO, with the lowest ROC-AUC (0.722),
  like the front/back problem in pilot 1. SAM 3D Body, which looks at the image, 0.393.

## If you want to get the full data

(Except the full program videos, I already uploaded everything to GitHub and Google Drive, see [File structure](#file-structure) above.)

FineFS is on [百度网盘](https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg), extract code `hri6`. About 43 GB zipped (videos 41 GB).
You can just open the link and download it, but it's really big, so it's easier to download it straight to Oscar:

1. You need your own 百度网盘 account with SVIP, otherwise it's super slow.
2. Get [BaiduPCS-Go](https://github.com/qjfoidnh/BaiduPCS-Go/releases) (linux-amd64) and log in with your `BDUSS` cookie
   (browser → pan.baidu.com → DevTools → Application → Cookies → `BDUSS`). Never share this value.
   ```bash
   ./BaiduPCS-Go login -bduss=<YOUR_BDUSS>
   ./BaiduPCS-Go transfer https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg hri6   # save to your own drive
   ./BaiduPCS-Go ls /                 # find the FineFS folder
   ./BaiduPCS-Go download /<FineFS folder> --saveto ~/scratch/FineFS
   ```
3. Unzip into `~/skate/FineFS/` (that's where the scripts look).
