# Pilot log (as of 2026-11-04)

## Topic
- (a) Task: single-camera jump video (takeoff to landing) → under-rotation call (none / q / < / <<),
  judged against official ISU technical-panel marks. Rotation counting is the first measurement step.
- (b) Question: can one camera reach official-level under-rotation judgment? If not, what blocks it —
  too few frames (25 fps), frames where facing direction is unreadable (tight air position, dark
  costume, blur, view angle), or monocular depth ambiguity?
- (c) Why: ISU has been testing a 6-camera AI system (no official date). The phone app OOFSkate
  (single camera) was used in NBC's 2026 Olympics commentary, with no published model or accuracy.
  Prior video work (e.g. VIFSS 2025) classifies jump type + rotation count, not under-rotation; the
  only under-rotation study we found used a waist IMU (BYU 2022, F1 0.66).
- Input correction (frame interpolation) is a diagnostic experiment chosen because the error analysis
  pointed to frame rate — not a pre-decided solution.

## Course logistics
- Presentation Dec 10 (in person), deliverables Dec 17.
- Report needs a division-of-labor section and a GenAI-usage section.
- Deliverables should reproduce the claims (keep this repo runnable).

## Measurement history
- v1: counted approach turns as rotations → v2: detect the fast-flip burst only.
- v2: picked the wrong person (biggest box) → v3: track the same skater frame to frame.
- v3: also limits the air window to ≤ 0.8 s and scores against the mark-implied range
  (none → planned; q / < → planned−0.5..planned; << → planned−1..planned−0.5).
- v3 blew up on jitter at 100 fps → v4: fps-independent counting (0.04 s median filter,
  ±0.3 hysteresis, state must hold 0.03 s); saves per-frame signals.

## Results (168 valid unmarked solo jumps, v4 counter)
| | 25 fps | ffmpeg 100 | RIFE 100 |
|---|---|---|---|
| overall | 45% | 50% | 51% |
| 2.5 rot | 53% | 47% | 55% |
| 3 rot | 56% | 60% | 64% |
| 3.5 rot | 40% | 54% | 42% |
| 4 rot | 13% | 22% | 30% |
| fixed/broken vs 25 | – | 29/20 | 24/14 |

- Neither interpolation gain is statistically clear (McNemar p≈0.25 ffmpeg, ≈0.14 RIFE).
  RIFE does not hurt slow jumps (consistent with ffmpeg artifacts causing the 2.5-rot drop) and helps quads most.
- An earlier 22-clip run showed 50→77%; that was small-sample inflation.

## FineFS 3D skeletons
- In-air rotation mostly lost: over ~2,400 solo jumps even unmarked jumps measured ~900° short;
  inspected triples/quads captured ~30–50% of the rotation.
- Facing angle jumps ~180° in a single frame (front/back ambiguity of a single view).

## Failure types from video inspection
- Too few frames: the 25 fps air window is truncated (0.36–0.40 s); at 100 fps it becomes a
  realistic ~0.7 s and the count is right (s10 3A, s12 3F, s19 3F).
- Body direction unreadable: tight air position, dark costume, blur, back/side view; the air window
  stays 0.1–0.4 s even at 100 fps (s17 4T, s18 4S fall). Mostly quads. (Based on a few videos.)
- Label ambiguity: '*' invalid jumps have unknown true rotations → excluded.
- Blur/side/missing fractions measured inside the detected window did not separate right vs wrong,
  because the window itself is truncated — a measurement limitation to fix.

## Next
- Scale clips from 200 to all solo jumps; extract 2D joint sequences (25 fps and RIFE 100 fps).
- Pose-sequence deep learning model (1D CNN / GRU / Transformer on per-frame joints) predicting the
  under-rotation level; rule baseline = 45%.
- Compare: rule vs learned 2D; 25 fps vs interpolated joints; optionally video features (VST / V-JEPA 2)
  and other interpolators (FILM, a diffusion-based one) — does AI interpolation invent rotation?
- Error analysis: does the learned model still fail on direction-unreadable jumps?
