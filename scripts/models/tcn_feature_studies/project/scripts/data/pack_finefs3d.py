"""Cut the original FineFS 3D joints to the same jump windows as our clips, and pack them like the 2D data.

  python scripts/data/pack_finefs3d.py     # -> dataset/ours/ablation/joints3d_finefs.npz

FineFS gives one skeleton file per program: skeleton/<sample>.npz["reconstruction"] (frames, 17, 3),
H36M joint order, 25 fps. Our clip = [start, end) seconds in clips.csv (already includes the 1 s padding),
so the 3D window is frames round(start*25) .. round(end*25).

Same layout as joints_25fps.npz, so load_dataset(joints="joints3d_finefs.npz") works:
  kpts (total_frames, 17, 3) float16 = x, y, z    offsets, names, width/height (0), fps (25)
H36M order: 0 pelvis, 1-3 right hip/knee/ankle, 4-6 left hip/knee/ankle, 7 spine, 8 thorax, 9 neck,
            10 head, 11-13 left shoulder/elbow/wrist, 14-16 right shoulder/elbow/wrist
"""
import argparse, os
import numpy as np, pandas as pd

FPS = 25.0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(here, "..", "..", "dataset", "ours", "clips.csv"))
    ap.add_argument("--skel", default=os.path.expanduser("~/skate/FineFS/skeleton"))
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "dataset", "ours", "ablation", "joints3d_finefs.npz"))
    a = ap.parse_args()
    clips = pd.read_csv(a.csv, keep_default_na=False)
    cache, keep, parts, offs, missing = {}, [], [], [0], 0
    for r in clips.itertuples():
        if r.sample not in cache:
            p = os.path.join(a.skel, f"{r.sample}.npz")
            cache = {r.sample: np.load(p)["reconstruction"] if os.path.exists(p) else None}   # one program at a time
        P = cache[r.sample]
        if P is None: missing += 1; continue
        i0, i1 = int(round(r.start * FPS)), min(len(P), int(round(r.end * FPS)))
        if i1 - i0 < 10: missing += 1; continue
        parts.append(P[i0:i1].astype(np.float16)); offs.append(offs[-1] + (i1 - i0)); keep.append(r.name)
    n = len(keep)
    np.savez_compressed(a.out, kpts=np.concatenate(parts), offsets=np.array(offs, np.int64), names=np.array(keep),
                        width=np.zeros(n, int), height=np.zeros(n, int), fps=np.full(n, FPS))
    print(f"{n} clips ({missing} without 3D), {offs[-1]} frames -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
