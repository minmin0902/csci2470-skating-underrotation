# Can one camera judge figure-skating jump under-rotation like the official ISU panel?

CSCI 2470 Deep Learning final project (Brown, Fall 2026)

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

| # | What we tried | Result | Problem found |
|---|---|---|---|
| 1 | Rotation from the provided 3D joints | Most in-air rotation lost; front/back flips | (A) front/back confusion with only one camera view |
| 2 | 2D pose, count left/right shoulder-order flips | 45% overall, quads 13% | (B) not enough frames at 25 fps |
| 3 | Simple interpolation (ffmpeg) to 100 fps | Fast jumps better, slow jumps worse | – |
| 4 | AI interpolation (RIFE) to 100 fps | 45→51% overall, quads 13→30%, slow jumps fine | (C) body direction not visible (tight position, blur, view) |

(B) gets better with more frames; (A) and (C) seem to come from using only one camera view.

## (c) Why

ISU has been testing an AI system with six cameras. The phone app OOFSkate analyzes jumps with one camera and was used in NBC's Olympic commentary, but its model and accuracy aren't public. We want to see how far one camera can actually go.

## Next

Train a deep learning model on joint sequences over the whole jump to predict under-rotation, and check whether it still fails on (C) jumps.

## Files

| File | What it does |
|---|---|
| `scripts/make_clips_finefs.py` | Cuts solo jumps from FineFS videos into clips + `clips.csv` (jump, rotations, mark) |
| `scripts/pilot_v4.py` | Pilot 2: 2D pose (YOLO11x-pose) per frame, counts rotations, scores against the mark |
| `scripts/rife_interp.py` | Pilot 4: RIFE interpolation 25 → 100 fps |
| `scripts/rot3d.py` | Pilot 1: rotation angle from FineFS 3D joints |
| `scripts/compare_results.py` | Accuracy table + McNemar test between two runs (e.g. 25 fps vs RIFE) |
| `slurm/*.sh` | Oscar job scripts (`env.sh` = environment; `pose_25`, `ffmpeg_100`, `rife_100`, `rot3d`) |

## Run (Oscar)

```bash
pip install -r requirements.txt && mkdir -p logs
python scripts/make_clips_finefs.py --ann ~/skate/FineFS/annotation --video ~/scratch/FineFS/video --max 200
sbatch slurm/pose_25.sh      # pilot 2
sbatch slurm/ffmpeg_100.sh   # pilot 3 (then run pilot_v4.py on clips_100)
sbatch slurm/rife_100.sh     # pilot 4
sbatch slurm/rot3d.sh        # pilot 1
python scripts/compare_results.py results_v4_25/results.csv results_v4_rife/results.csv --names 25fps RIFE
```

## Getting the data

FineFS ([GitHub](https://github.com/yanliji/FineFS-dataset)) is shared on [Baidu Drive](https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg) (extract code `hri6`). About 48 GB in total (videos 46 GB).

**Easiest:** ask MinJoo for read access to her copy on Oscar (`/oscar/scratch/mkim341/FineFS`).

**Download yourself (on Oscar):**
1. Make a Baidu account. Baidu SVIP is needed for usable download speed.
2. Get [BaiduPCS-Go](https://github.com/qjfoidnh/BaiduPCS-Go/releases) (linux-amd64) and log in with your `BDUSS` cookie
   (browser → pan.baidu.com → DevTools → Application → Cookies → `BDUSS`). Never share this value.
   ```bash
   ./BaiduPCS-Go login -bduss=<YOUR_BDUSS>
   ./BaiduPCS-Go transfer https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg hri6   # save to your own drive
   ./BaiduPCS-Go ls /                                                            # find the FineFS folder
   ./BaiduPCS-Go download /<FineFS folder> --saveto ~/scratch/FineFS
   ```
3. Unzip into `~/scratch/FineFS/{annotation,video,skeleton,video_features}` (wait until the download finishes first).

Paths used by the scripts: annotations `~/skate/FineFS/annotation`, videos `~/scratch/FineFS/video`, 3D joints `~/scratch/FineFS/skeleton`.
