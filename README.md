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

### Pilot details

**Setup.** 200 solo-jump clips; accuracy on 168 unmarked jumps (`*` invalid jumps excluded).
Rotations = shoulder/hip left-right flips ÷ 2 (one flip per half turn seen from the camera).

| Rotation count correct | 25 fps | ffmpeg 100 fps | RIFE 100 fps |
|---|---|---|---|
| overall | 45% | 50% | 51% |
| 2.5 rot | 53% | 47% | 55% |
| 3 rot | 56% | 60% | 64% |
| 3.5 rot | 40% | 54% | 42% |
| 4 rot | 13% | 22% | 30% |
| fixed / broken vs 25 fps | – | 29 / 20 | 24 / 14 |

- Neither gain is statistically clear yet (McNemar p ≈ 0.25 ffmpeg, ≈ 0.14 RIFE).
- (A) 3D joints: even unmarked jumps measured ~900° short (~2,400 solo jumps); facing angle jumps ~180° in one frame.
- (B) examples: 25 fps air window cut to 0.36–0.40 s → ~0.7 s and correct count at 100 fps (s10 3A, s12 3F, s19 3F).
- (C) examples: air window stays 0.1–0.4 s even at 100 fps (s17 4T, s18 4S fall); mostly quads.
- Limitation: blur/side-view/missing-pose fractions inside the detected window didn't separate right vs wrong, because the window itself is cut short.

**Counter versions** (`pilot_v4.py` is the current one)
- v1 → v2: count only the fast-flip burst, not approach turns
- v2 → v3: track the same skater frame to frame; air window ≤ 0.8 s; score against the mark (none → planned, `q`/`<` → planned−0.5…planned, `<<` → planned−1…planned−0.5)
- v3 → v4: same counting rule at any fps (0.04 s median filter, ±0.3 hysteresis, 0.03 s hold); saves per-frame signals (`--recount`)

## (c) Why

ISU has been testing an AI system with six cameras. The phone app OOFSkate analyzes jumps with one camera and was used in NBC's Olympic commentary, but its model and accuracy aren't public. We want to see how far one camera can actually go.

## Next

Train a deep learning model on joint sequences over the whole jump to predict under-rotation, and check whether it still fails on (C) jumps.

- Scale from 200 clips to all ~2,400 solo jumps; extract 2D joints at 25 fps and RIFE 100 fps
- Model: 1D CNN / GRU / Transformer on per-frame joints; baseline = the rule above (45%)
- Compare: rule vs learned; 25 fps vs interpolated joints; optionally video features (VST / V-JEPA 2) and other interpolators (FILM, diffusion-based)

**Schedule.** Presentation Dec 10, deliverables Dec 17. Report needs division-of-labor and GenAI-usage sections.

## Files

| File | What it does |
|---|---|
| `scripts/make_clips_finefs.py` | Cuts solo jumps from FineFS videos into clips + `clips.csv` (jump, rotations, mark) |
| `scripts/pilot_v1.py` | Pilot 2, v1: first 2D rotation counter (also tried phone-like degraded versions) |
| `scripts/pilot_v2.py` | Pilot 2, v2: counts only the fast-flip burst (airtime) |
| `scripts/pilot_v3.py` | Pilot 2, v3: skater tracking, ≤0.8 s air window, mark-aware scoring |
| `scripts/pilot_v4.py` | Pilot 2, v4 (current): same counting rule at any fps, used for pilots 2–4 |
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
