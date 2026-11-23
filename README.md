# Can one camera judge figure-skating jump under-rotation like the official ISU panel?

CSCI 2470 Deep Learning final project (Brown, Fall 2026)

## File structure

```
dataset/                    ready-to-use training data (no Oscar needed)
  clips.csv                 one row per solo jump: name, split, jump, rotations, judges' mark, label, invalid
  joints_25fps.npz          2D joints for every clip (17 COCO joints, x/y/confidence per frame)
  joints_rife100_test.npz   same, but test set only at 100 fps (RIFE), for the frame-rate ablation
scripts/
  make_clips_finefs.py      cut each solo jump out of the FineFS program videos -> clips + clips.csv
  extract_joints.py         YOLO11x-pose on every frame, follow the skater -> one .npz per clip
  pack_joints.py            pack all per-clip .npz files into one file in dataset/
  dataset.py                load_dataset("train" / "test") -> list of {kpts, label, ...}
  rife_interp.py            RIFE frame interpolation, 25 fps -> 100 fps
  rot3d.py                  pilot 1: rotation from FineFS 3D joints
  pilot_v1.py ... v4.py     pilot 2-4: count rotations from 2D shoulder/hip flips (v4 = current)
  compare_results.py        compare two pilot runs (accuracy, fixed/broken, McNemar test)
slurm/                      Oscar jobs
  env.sh                    load Python + venv (edit for your account)
  cut_all.sh                cut all solo jumps
  joints_all.sh             2D joints for all clips (25 fps)
  rife_test.sh              RIFE 100 fps for the test clips
  joints_rife.sh            2D joints for the RIFE test clips
  small_test_clips.sh       small (480p) test clips for quick viewing
  rot3d.sh, pose_25.sh, ffmpeg_100.sh, rife_100.sh   pilot jobs
requirements.txt
```

The videos themselves (FineFS programs and our cut clips) are too big for GitHub, see [Getting the data](#getting-the-data).

## (a) Task and data

**Data: FineFS.** 1,167 videos from ISU international competitions (25 fps broadcast videos), with:
1. the program video
2. each element's name and time (e.g. 3Lz at 1:25–1:27)
3. the judges' under-rotation mark for each jump
   - `q`: a quarter short
   - `<`: more than a quarter but less than a half turn short
   - `<<`: half a turn or more short
4. 3D joints estimated by AI from the video

**Task.** Input: one jump video (takeoff to landing). Output: none / `q` / `<` / `<<`, compared with the judges' mark.

## (b) Pilots

FineFS has 4,585 jumps (about 2,400 solo jumps), but for these pilots we only used **200 solo jumps** first, to quickly see what works and what breaks.

1. **Can we just read the rotation from 3D joints?**
   FineFS already gives 3D joints, so we first tried measuring the rotation angle from them directly.
   But most of the in-air rotation was missing, and the body sometimes flipped front/back in one frame.
   → **(A) front/back confusion**, because 3D from only one camera view can't tell front from back.

2. **Then what about 2D pose?**
   So we went to 2D: we counted how many times the left/right shoulder order flips (one flip = half a turn).
   It got 45% overall, but only 13% on quads. The faster the jump, the worse it got.
   → We guessed **(B) not enough frames**: at 25 fps the skater turns too much between two frames.

3. **Is it really the frame rate? Let's add frames (simple interpolation).**
   To check (B), we made 100 fps videos with simple interpolation (ffmpeg) and counted again.
   Fast jumps got better, so frames do matter. But slow jumps got worse, probably because simple interpolation makes blurry, broken in-between frames.

4. **Then use AI interpolation (RIFE).**
   AI interpolation makes cleaner in-between frames. Slow jumps were fine, quads went 13→30%, and overall 45→51%.
   But some jumps still failed even at 100 fps. When we watched them, the body direction just wasn't visible: tight air position, blur, or a back/side view.
   → **(C) body direction not visible**

So basically, (B) gets better with more frames, but (A) and (C) seem to come from using only one camera view.

### Code for each pilot (same order as above)

**0. Make the jump clips** — `scripts/make_clips_finefs.py`
Reads the FineFS labels, finds solo jumps, and cuts each one out of the program video (with a little padding before and after).
Saves the clips to `clips/` and a list to `clips.csv` (clip name, jump, planned rotations, judges' mark). We used `--max 200`.

**1. 3D joints** — `scripts/rot3d.py`
For each solo jump, takes the FineFS 3D joints and computes which way the body faces (from hips + shoulders, seen from above) every frame.
Then it finds the fast-spinning part and measures how many degrees the skater turned, and compares that with the planned rotations and the judges' mark. Output: `rot3d.csv`.

**2. 2D pose counting** — `scripts/pilot_v1.py` → `v2` → `v3` → `v4`
Runs YOLO11x-pose on every frame, picks the skater, and makes one number per frame: how much the left shoulder/hip is to the left of the right one (+ = facing the camera, − = back to the camera).
Every time that number flips sign = half a turn, so rotations = flips ÷ 2. Then it checks the answer against the judges' mark.
We didn't get it right the first time, so there are 4 versions. Each one fixes a problem we found by watching the videos:

| Version | Problem we found | What we changed |
|---|---|---|
| `pilot_v1.py` | First try. It also counted the turns *before* the jump (approach steps), so it overcounted. | – |
| `pilot_v2.py` | Same overcounting problem from v1. | In the air, skaters spin way faster than on the ice, so we only count the **fastest burst** of flips. |
| `pilot_v3.py` | Sometimes it picked the wrong person (it just took the biggest box), and the burst window could get too long. | **Follow the same skater** frame to frame, cap the air time at **0.8 s**, and score against the judges' mark (e.g. a `<<` 3-turn jump really did 2–2.5 turns). |
| `pilot_v4.py` | At 100 fps, small jitters looked like extra flips, so the count blew up. | Use the **same rule at any fps**: smooth a bit (0.04 s), only count clear flips (±0.3), and they must last 0.03 s. Also saves the per-frame signal so you can re-count without the GPU (`--recount`). |

`pilot_v4.py` is the one we use now, and pilots 3 and 4 just run it on the 100 fps clips. (v1 and v2 were written for YouTube clips, so they may need small changes to run on FineFS clips.)

**3. Simple interpolation** — `slurm/ffmpeg_100.sh`
Turns every 25 fps clip into 100 fps with ffmpeg's `minterpolate` (no AI, CPU only) → `clips_100/`. Then we run `pilot_v4.py` on those clips.

**4. AI interpolation** — `scripts/rife_interp.py`
Uses RIFE (v4.26, through the `ccvfi` package) to create 3 new frames between every pair of frames, so 25 fps → 100 fps → `clips_rife/`. Then we run `pilot_v4.py` on those clips.

**Comparing the runs** — `scripts/compare_results.py`
Takes two `results.csv` files (e.g. 25 fps vs RIFE), matches the same jumps, and prints accuracy by rotation, how many jumps got fixed / broken, and a McNemar test p-value.

**Oscar jobs** — `slurm/`
`env.sh` loads Python and the venv (edit for your account). `rot3d.sh` = pilot 1, `pose_25.sh` = pilot 2, `ffmpeg_100.sh` = pilot 3, `rife_100.sh` = pilot 4.

### Pilot details

**How we count rotations (2D).** When a skater spins, their left and right shoulders (and hips) swap sides on the screen every half turn. So we just count how many times they swap, and divide by 2. Simple, but it only works if we can actually see the swap!

**Setup.** Out of ~2,400 solo jumps, we only cut 200 for now. For accuracy we only used the 168 jumps with no under-rotation mark (so we know the real number of rotations), and skipped `*` invalid jumps.

| Rotation count correct | 25 fps (original) | ffmpeg 100 fps | RIFE 100 fps |
|---|---|---|---|
| overall | 45% | 50% | 51% |
| 2.5 rot | 53% | 47% | 55% |
| 3 rot | 56% | 60% | 64% |
| 3.5 rot | 40% | 54% | 42% |
| 4 rot (quads) | 13% | 22% | 30% |
| fixed / broken vs 25 fps | – | 29 / 20 | 24 / 14 |

What we saw:
- **It's not significant yet.** With only 168 jumps, neither gain passes a statistical test (McNemar p ≈ 0.25 for ffmpeg, ≈ 0.14 for RIFE). We need more clips.
- **(A) 3D joints don't really rotate.** Over ~2,400 solo jumps, even clean jumps came out ~900° short, and the body direction sometimes flips ~180° in one frame. The AI basically can't tell front from back with one camera.
- **(B) Too few frames.** In a quad the skater turns almost a quarter turn between two frames at 25 fps, so we miss swaps and the "in the air" window gets cut to ~0.4 s. With 100 fps it goes back to a realistic ~0.7 s and the count becomes right (e.g. s10 3A, s12 3F, s19 3F).
- **(C) Can't see the direction.** Some jumps still fail at 100 fps: tight air position, motion blur, or a back/side view, so the shoulders just look like one blob (e.g. s17 4T, s18 4S fall). These are mostly quads.
- **One thing we couldn't measure well:** we tried scoring "how blurry / side-on / missing" each jump is, but it didn't separate right vs wrong, because the air window itself was already cut short. Need a better way.

## (c) Why

ISU has been testing an AI system with six cameras. The phone app OOFSkate analyzes jumps with one camera and was used in NBC's Olympic commentary, but its model and accuracy aren't public. We want to see how far one camera can actually go.

## Next

We're planning to train a deep learning model that looks at the joint movement over the whole jump to predict under-rotation, and check whether it still fails on jumps like (C). If you have any other ideas for how to train it, please take a look and let us know!

- Scale from 200 clips to all ~2,400 solo jumps; extract 2D joints at 25 fps and RIFE 100 fps
- Model: 1D CNN / GRU / Transformer on per-frame joints; baseline = the rule above (45%)
- Compare: rule vs learned; 25 fps vs interpolated joints; optionally video features (VST / V-JEPA 2) and other interpolators (FILM, diffusion-based)

## Dataset for training (new)

The pilots used 200 jumps and only kept one number per frame. For training we need all solo jumps and all 17 joints.

```bash
mkdir -p logs
sbatch slurm/cut_all.sh      # cut every solo jump (1 s padding) -> ~/skate/data/clips + clips.csv
sbatch slurm/joints_all.sh   # after cutting: 17 joints per frame -> ~/skate/data/joints/<name>.npz
```

- `clips.csv`: one row per jump: `name, sample, split, start, end, pad, jump, rotations, mark, label, invalid`.
  `label` is the answer (`ok` / `q` / `<` / `<<`). `invalid` = 1 means a `*` jump (probably drop it).
- `joints/<name>.npz`: `kpts` (frames, 17, 3) = x, y, confidence for the 17 COCO joints (NaN if no person found), `box`, `fps`, `width`, `height`.
- `split`: FineFS has 933 train / 234 test programs, but we couldn't find the official list, so we made a fixed random split with the same counts **by program** (seed 2470). Please always use this column so we all test on the same jumps.


**Use the packed data (no Oscar needed):** `dataset/joints_25fps.npz` + `dataset/clips.csv` are in this repo.
```python
import sys; sys.path.insert(0, "scripts")
from dataset import load_dataset
train, test = load_dataset("train"), load_dataset("test")   # '*' invalid jumps dropped
x, y = train[0]["kpts"], train[0]["label"]                   # (frames, 17, 3), 'ok' / 'q' / '<' / '<<'
```
To rebuild it on Oscar: `python scripts/pack_joints.py`.
For the 100 fps test joints: `load_dataset("test", joints="joints_rife100_test.npz")`. We only use these to re-score the rule baseline at 25 vs 100 fps (models are trained on 25 fps).

## Run (Oscar)

```bash
pip install -r requirements.txt && mkdir -p logs
python scripts/make_clips_finefs.py --ann ~/skate/FineFS/annotation --video ~/skate/FineFS/video --max 200   # 0
sbatch slurm/rot3d.sh        # pilot 1
sbatch slurm/pose_25.sh      # pilot 2
sbatch slurm/ffmpeg_100.sh   # pilot 3 (then run pilot_v4.py on clips_100)
sbatch slurm/rife_100.sh     # pilot 4
python scripts/compare_results.py results_v4_25/results.csv results_v4_rife/results.csv --names 25fps RIFE
```

## Getting the data

FineFS ([GitHub](https://github.com/yanliji/FineFS-dataset)) is shared on [Baidu Drive](https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg) (extract code `hri6`). About 48 GB in total (videos 46 GB).

**Easiest:**
- Joints + labels are already in `dataset/` in this repo, so for training you don't need any videos.
- The cut jump clips (2,934 clips, full quality, ~3.9 GB) + `clips.csv` are in our shared Google Drive folder: `2470 team project/skate/clips`.
- Oscar home folders can't be shared with other users, so if you need the full program videos, download them yourself (below).

**Download yourself (on Oscar):**
1. You can use your 百度网盘 account, but SVIP is needed for usable download speed.
2. Get [BaiduPCS-Go](https://github.com/qjfoidnh/BaiduPCS-Go/releases) (linux-amd64) and log in with your `BDUSS` cookie
   (browser → pan.baidu.com → DevTools → Application → Cookies → `BDUSS`). Never share this value.
   ```bash
   ./BaiduPCS-Go login -bduss=<YOUR_BDUSS>
   ./BaiduPCS-Go transfer https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg hri6   # save to your own drive
   ./BaiduPCS-Go ls /                                                            # find the FineFS folder
   ./BaiduPCS-Go download /<FineFS folder> --saveto ~/scratch/FineFS
   ```
3. Unzip into `~/skate/FineFS/{annotation,video,skeleton,video_features}` (wait until the download finishes first).

Paths used by the scripts: annotations `~/skate/FineFS/annotation`, videos `~/skate/FineFS/video`, 3D joints `~/skate/FineFS/skeleton`.
