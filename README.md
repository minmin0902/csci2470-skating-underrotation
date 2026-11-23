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
    joints_25fps.npz        2D joints for every clip (17 COCO joints, x/y/confidence per frame)
pilots/                     the 4 pilots from section (b): code, Oscar jobs, results (see pilots/README.md)
scripts/
  data/                     build the training data
    make_clips_finefs.py    cut each solo jump out of the FineFS program videos -&gt; clips + clips.csv
    extract_joints.py       YOLO11x-pose on every frame, follow the skater -&gt; one .npz per clip
    pack_joints.py          pack all per-clip .npz files into one file in dataset/ours/
    dataset.py              load_dataset("train" / "test") -&gt; list of {kpts, label, ...}
slurm/                      job files for Oscar (Brown's cluster): run them with sbatch. Not needed on your own computer or Colab
  env.sh                    load Python + venv (edit for your account)
  cut_all.sh                cut all solo jumps
  joints_all.sh             2D joints for all clips (25 fps)
  small_test_clips.sh       small (480p) test clips for quick viewing
requirements.txt
</pre>

Original vs. ours: the judges' marks, element times, videos and 3D joints are from FineFS.
We made the jump clips, the 2D joints, the train/test split, and the `label` column.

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

Train a deep learning model on the joint movement over the whole jump, and check if it still fails on (C)-type jumps. If you have other ideas, let us know!

- Data: all 2,934 solo jumps, 2D joints at 25 fps (done, see below)
- Models: 1D CNN / GRU / Transformer on per-frame joints
- Baselines: simple ones like "always ok", and the pilot rule (re-scored on our test set)
- Optional: video features (VST / V-JEPA 2)

## Dataset for training

This is the data we made for training, in `dataset/ours/`.
We took every solo jump in FineFS (2,934), cut it out of the full video (1 s before and after),
and ran a 2D pose model (YOLO11x-pose) on every frame to get 17 joints.
So each jump = a sequence of joints (input) + the judges' mark (answer).

How to load it:

```python
import sys; sys.path.insert(0, "scripts/data")
from dataset import load_dataset
train, test = load_dataset("train"), load_dataset("test")   # 2,302 / 555 jumps ('*' jumps dropped)
x, y = train[0]["kpts"], train[0]["label"]                   # (frames, 17, 3), 'ok' / 'q' / '<' / '<<'
```

- `kpts`: x, y, confidence for 17 joints per frame. Raw pixels, NaN if no person found. Normalize it yourself (e.g. by hip center and torso length).
- `label`: ok 2,517 / `<` 279 / `q` 71 / `<<` 67. Only ~14% are under-rotated, so accuracy alone is misleading.
- `split`: we couldn't find FineFS's official split, so we made one with the same counts (933 / 234 programs), split **by program**, seed 2470. Please always use this so we all test on the same jumps.
- `clips.csv` columns: `name, sample, split, start, end, pad, jump, rotations, mark, label, invalid` (`invalid` = 1 is a `*` jump).
- Want to watch the jumps? Our cut clips (2,934, full quality, 3.9 GB) are in Google Drive `2470 team project/skate/clips`.

If you want to make it again yourself (on Oscar):
```bash
mkdir -p logs
sbatch slurm/cut_all.sh               # cut every solo jump (1 s padding) -> ~/skate/data/clips + clips.csv
sbatch slurm/joints_all.sh            # 17 joints per frame -> ~/skate/data/joints/<name>.npz
python scripts/data/pack_joints.py    # pack everything -> dataset/ours/
```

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
