# Can one camera judge figure-skating under-rotation?

CSCI 2470 (Deep Learning, Brown, Fall 2026) final project.

**Task.** Given a single-camera video of a jump (takeoff to landing), call its under-rotation level
— none / `q` (a quarter short) / `<` (more than a quarter but less than a half short) /
`<<` (half a turn or more short) — and compare against the official ISU technical-panel marks.

**Question.** How close can one camera get to the official call, and when it fails, what blocks it:
too few frames (25 fps), frames where the body direction can't be read (tight air position, blur,
viewpoint), or depth ambiguity of a single view?

## Data: FineFS

- 1,167 programs from ISU international competitions, 25 fps broadcast video (train 933 / test 234 programs)
- 4,585 jumps (about 2,400 solo jumps); under-rotation marks: `<` 607, `q` 156, `<<` 115
- Provided: per-element annotations with the judges' marks, AI-estimated 3D skeletons (H36M-17), VST video features

Data lives on Oscar and is **not** in this repo:

| what | path on Oscar |
|---|---|
| annotations | `~/skate/FineFS/annotation` |
| videos | `~/scratch/FineFS/video` |
| 3D skeletons | `~/scratch/FineFS/skeleton` |
| VST features (unused so far) | `~/scratch/FineFS/video_features` |

## Repo layout

```
scripts/
  make_clips_finefs.py   cut solo jumps out of the program videos -> clips/ + clips.csv
  pilot_v4.py            2D pose (YOLO11x-pose) + rotation count, mark-aware scoring
  rife_interp.py         AI frame interpolation 25 -> 100 fps (RIFE v4.26 via ccvfi)
  compare_results.py     accuracy table + McNemar test between two runs
  rot3d.py               rotation angle from FineFS's 3D skeletons
  diag3d.py              plots the 3D facing angle for a few jumps
slurm/                   Oscar job scripts (edit slurm/env.sh for your account)
archive/                 earlier pilot versions (v1-v3), kept for the record
docs/pilot_log.md        full pilot notes and findings
```

## How to run (on Oscar, from the repo root)

```bash
pip install -r requirements.txt              # once, inside your venv
mkdir -p logs
python scripts/make_clips_finefs.py --ann ~/skate/FineFS/annotation \
       --video ~/scratch/FineFS/video --max 200          # -> clips/, clips.csv
sbatch slurm/pose_25.sh                                  # -> results_v4_25/
sbatch slurm/rife_100.sh                                 # -> clips_rife/, results_v4_rife/
sbatch slurm/ffmpeg_100.sh                               # non-AI interpolation baseline -> clips_100/
python scripts/compare_results.py results_v4_25/results.csv results_v4_rife/results.csv --names 25fps RIFE
sbatch slurm/rot3d.sh                                    # 3D-skeleton check -> rot3d.csv
```

`pilot_v4.py --recount` re-counts from the saved per-frame signals (`OUT/sig/*.npz`) without the GPU.

## Pilot results so far (200 solo-jump clips, 168 unmarked used for accuracy)

How the 2D rule counts: the left/right order of shoulders and hips flips every half turn
seen from the camera, so rotations = flips / 2.

| rotation count correct | 25 fps | ffmpeg 100 fps | RIFE 100 fps |
|---|---|---|---|
| overall | 45% | 50% | 51% |
| 2.5 rot | 53% | 47% | 55% |
| 3 rot | 56% | 60% | 64% |
| 3.5 rot | 40% | 54% | 42% |
| 4 rot (quads) | 13% | 22% | 30% |

Neither interpolation gain is statistically clear yet (McNemar p ≈ 0.25 ffmpeg, ≈ 0.14 RIFE).

What we found:
- **(A) 3D skeletons:** FineFS's single-view 3D skeletons lose most of the in-air rotation and
  flip front/back (~180° jumps in one frame).
- **(B) Too few frames:** at 25 fps the air window gets truncated for fast jumps; interpolation helps.
  Simple ffmpeg interpolation hurts slow jumps; RIFE doesn't, and helps quads most.
- **(C) Body direction not visible:** remaining failures (mostly quads) have tight air positions,
  blur, or back/side views where facing direction can't be read even at 100 fps.

## Next

Train a deep learning model on per-frame joint sequences to predict the under-rotation level,
compare it with the rule above, and check whether it still fails on (C)-type jumps.
See `docs/pilot_log.md` for details.
