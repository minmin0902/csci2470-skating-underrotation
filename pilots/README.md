# Pilots

Before training anything, we ran 4 quick pilots on **200 solo jumps**. The story is in [(b) of the main README](../README.md#b-pilots).

```
pilots/
  scripts/
    rot3d.py                pilot 1: rotation from FineFS 3D joints
    pilot_v1.py ... v4.py   pilot 2-4: count rotations from 2D shoulder/hip flips (v4 = current)
    rife_interp.py          pilot 4: RIFE frame interpolation, 25 fps -> 100 fps
    compare_results.py      compare two pilot runs (accuracy, fixed/broken, McNemar test)
  slurm/                    Oscar jobs: rot3d.sh (1), pose_25.sh (2), ffmpeg_100.sh (3), rife_100.sh (4)
```

All commands run from the repo root.

## How we count rotations (2D)

When a skater spins, the left and right shoulders swap sides on screen every half turn. So we count the swaps and divide by 2. Simple, but it only works if you can actually see the swap.

## Code for each pilot

**0. Cut the clips** — `scripts/data/make_clips_finefs.py --max 200`
Finds solo jumps in the FineFS labels and cuts them out of the program videos.

**1. 3D joints** — `pilots/scripts/rot3d.py`
Gets the body direction from the FineFS 3D hips + shoulders every frame, then measures how many degrees the skater turned in the air. Output: `rot3d.csv`.

**2. 2D pose** — `pilots/scripts/pilot_v1.py` → `v4`
YOLO11x-pose on every frame, then one number per frame: is the left shoulder/hip left of the right one? (+ = facing camera, − = back to camera). Sign flip = half a turn.
It took 4 tries, each fixing something we saw in the videos:

| Version | Problem | Fix |
|---|---|---|
| `v1` | Also counted turns before the jump, so it overcounted | – |
| `v2` | Same | Only count the **fastest burst** of flips (skaters spin way faster in the air) |
| `v3` | Picked the wrong person (biggest box), window too long | **Follow the same skater**, cap air time at **0.8 s** |
| `v4` | At 100 fps, small jitters looked like flips | Same rule at any fps: smooth 0.04 s, only clear flips (±0.3) lasting 0.03 s. Saves the signal so you can `--recount` without GPU |

We use `v4` now. (`v1`/`v2` were made for YouTube clips, may need small changes.)

**3. Simple interpolation** — `pilots/slurm/ffmpeg_100.sh`
ffmpeg `minterpolate`, 25 → 100 fps (no AI, CPU only), then `pilot_v4.py` again.

**4. AI interpolation** — `pilots/scripts/rife_interp.py`
RIFE v4.26 (`ccvfi` package) adds 3 frames between every pair, 25 → 100 fps, then `pilot_v4.py` again.

**Compare** — `pilots/scripts/compare_results.py`
Takes two `results.csv`, prints accuracy by rotation, fixed/broken jumps, and a McNemar p-value.

## Results

Only the 168 jumps with no under-rotation mark (so we know the real rotation count), no `*` jumps.

| Rotation count correct | 25 fps | ffmpeg 100 fps | RIFE 100 fps |
|---|---|---|---|
| overall | 45% | 50% | 51% |
| 2.5 rot | 53% | 47% | 55% |
| 3 rot | 56% | 60% | 64% |
| 3.5 rot | 40% | 54% | 42% |
| 4 rot (quads) | 13% | 22% | 30% |
| fixed / broken vs 25 fps | – | 29 / 20 | 24 / 14 |

What we saw:
- **Not significant yet.** Only 168 jumps, McNemar p ≈ 0.25 (ffmpeg), 0.14 (RIFE).
- **(A) 3D doesn't rotate.** Even clean jumps came out ~900° short, and the direction sometimes flips ~180° in one frame.
- **(B) Too few frames.** At 25 fps a quad turns almost a quarter per frame, so we miss swaps and the air time shrinks to ~0.4 s. At 100 fps it's a realistic ~0.7 s (e.g. s10 3A, s12 3F, s19 3F got fixed).
- **(C) Direction not visible.** Tight air position, blur, back/side view: the shoulders look like one blob (e.g. s17 4T, s18 4S). Mostly quads.
- We tried scoring "how blurry / side-on" each jump is, but it didn't separate right vs wrong. Need a better way.

## Run (Oscar)

```bash
pip install -r requirements.txt && mkdir -p logs
python scripts/data/make_clips_finefs.py --ann ~/skate/FineFS/annotation --video ~/skate/FineFS/video --max 200
sbatch pilots/slurm/rot3d.sh        # pilot 1
sbatch pilots/slurm/pose_25.sh      # pilot 2
sbatch pilots/slurm/ffmpeg_100.sh   # pilot 3 (then run pilot_v4.py on clips_100)
sbatch pilots/slurm/rife_100.sh     # pilot 4
python pilots/scripts/compare_results.py results_v4_25/results.csv results_v4_rife/results.csv --names 25fps RIFE
```
