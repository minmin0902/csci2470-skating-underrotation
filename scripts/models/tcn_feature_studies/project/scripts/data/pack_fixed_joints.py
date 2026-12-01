"""Turn Judy's pose-recovery output into our normal 2D joints file (same layout as joints_25fps.npz).

Judy's package (RTMPose-x + YOLOX-x + ViTPose, run on Oscar) re-finds the skater only in the frames where
our YOLO found nobody. Its merged output is results/joints_candidates.npz. This script keeps it simple:

  python scripts/data/pack_fixed_joints.py      # -> dataset/ours/ablation/joints_25fps_fixed.npz

Rule:
  - original YOLO points stay exactly as they were (also the low-confidence ones, like before)
  - points the recovery added (RTMPose / ViTPose / short-gap optical flow) are kept only where its
    auto_screen_mask is True (it drops new points with an uncertain person, a sudden jump, no person box, ...)
  - human-checked points stay (train clips only, we removed the test ones before running it)
  - frames a human marked "skater not visible" stay empty
  - scores are clipped to 0-1, so the different models' scores look the same to our model

Extra array in the output: source (frames, 17) = 0 YOLO original, 1 filled by the recovery, 2 human-checked.
Load it like the normal file:  load_dataset("train", joints="joints_25fps_fixed.npz")
"""
import argparse, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "..", "..", "dataset", "ours")
NEW = (1, 4, 6)          # Judy's point_source codes: rtmpose_x, vitpose, short-gap optical flow


def empty(k):
    return ~np.isfinite(k[..., 0]).any(1)                       # frame with no joint at all


def has_long_gap(m, n=8):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return bool(((np.where(d == -1)[0] - np.where(d == 1)[0]) >= n).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/skating_project/skating_pose_batch/results/joints_candidates.npz"))
    ap.add_argument("--ref", default=os.path.join(OURS, "ablation", "joints_25fps.npz"))
    ap.add_argument("--csv", default=os.path.join(OURS, "clips.csv"))
    ap.add_argument("--out", default=os.path.join(OURS, "ablation", "joints_25fps_fixed.npz"))
    a = ap.parse_args()

    z, ref = np.load(a.src), np.load(a.ref)
    assert (z["names"] == ref["names"]).all() and (z["offsets"] == ref["offsets"]).all(), "clips differ from joints_25fps.npz"
    before = ref["kpts"].astype(np.float32)
    k = z["kpts"].astype(np.float32).copy()
    src, screen = z["point_source"], z["auto_screen_mask"]

    orig = src == 0                                             # untouched YOLO points must be identical
    assert np.array_equal(np.isnan(k[orig]), np.isnan(before[orig])) and np.allclose(k[orig], before[orig], equal_nan=True)

    new = np.isin(src, NEW) & np.isfinite(k[..., 0])
    drop = new & ~screen
    k[drop] = np.nan
    k[..., 2] = np.clip(k[..., 2], 0, 1)
    source = np.zeros(src.shape, np.uint8)
    source[new & screen] = 1
    source[(src == 2) & np.isfinite(k[..., 0])] = 2

    # stats
    offs, names = z["offsets"], z["names"]
    split = pd.read_csv(a.csv, keep_default_na=False).set_index("name")["split"].reindex(names).to_numpy()
    clip_of = np.repeat(np.arange(len(names)), np.diff(offs))
    eb, ea = empty(before), empty(k)
    print(f"frames {len(k)} | fully empty frames: {eb.sum()} -> {ea.sum()}")
    for s in ("train", "test"):
        f = split[clip_of] == s
        print(f"  {s:5s}: {eb[f].sum()} -> {ea[f].sum()}")
    gb = sum(has_long_gap(eb[offs[i]:offs[i + 1]]) for i in range(len(names)))
    ga = sum(has_long_gap(ea[offs[i]:offs[i + 1]]) for i in range(len(names)))
    print(f"clips with an 8+ frame gap (0.3 s): {gb} -> {ga}")
    print(f"new points: added {new.sum()}, kept {(new & screen).sum()} ({(new & screen).sum() / max(new.sum(), 1):.0%}), "
          f"dropped {drop.sum()} (uncertain person / sudden jump / no box)")
    print(f"human-checked points: {(source == 2).sum()} | frames marked 'skater not visible': {(src == 5).any(1).sum()}")

    np.savez_compressed(a.out, kpts=k.astype(np.float16), offsets=offs, names=names, width=z["width"],
                        height=z["height"], fps=z["fps"], source=source)
    print(f"-> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
