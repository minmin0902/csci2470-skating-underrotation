"""Pack the SAM 3D Body joints (one file per clip) into one file, like the 2D data.

  python scripts/data/pack_sam3d.py     # -> dataset/ours/joints3d_sam3db.npz

SAM 3D Body gives 70 joints (MHR70). We keep 17 in the SAME order as our 2D COCO joints,
so the model code can treat it like 2D, just with z instead of confidence:
  0 nose, 1-4 eyes/ears, 5/6 L/R shoulder, 7/8 L/R elbow, 9/10 L/R wrist, 11/12 L/R hip,
  13/14 L/R knee, 15/16 L/R ankle
Format name in scripts/models/common.py: "coco3d". Camera space, y points down. NaN = no person.
"""
import argparse, os
import numpy as np, pandas as pd

# MHR70 index for each COCO joint (wrists: 62 = left, 41 = right; hands come after the feet in MHR70)
MHR_TO_COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def main():
    here = os.path.dirname(os.path.abspath(__file__)); d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(here, "..", "..", "dataset", "ours", "clips.csv"))
    ap.add_argument("--src", default=f"{d}/joints3d_sam3db")
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "dataset", "ours", "joints3d_sam3db.npz"))
    a = ap.parse_args()
    clips = pd.read_csv(a.csv, keep_default_na=False)
    keep, parts, offs, missing = [], [], [0], []
    for n in clips["name"]:
        p = os.path.join(a.src, f"{n}.npz")
        if not os.path.exists(p): missing.append(n); continue
        k = np.load(p)["kp3d"][:, MHR_TO_COCO]
        parts.append(k.astype(np.float16)); offs.append(offs[-1] + len(k)); keep.append(n)
    K = np.concatenate(parts).astype(np.float32)

    # sanity check: forearm (elbow-wrist) should be about as long as upper arm (shoulder-elbow), not 0 or huge
    up = np.nanmedian(np.linalg.norm(K[:, [5, 6]] - K[:, [7, 8]], axis=-1))
    fo = np.nanmedian(np.linalg.norm(K[:, [7, 8]] - K[:, [9, 10]], axis=-1))
    print(f"upper arm {up:.2f} m, forearm {fo:.2f} m  (should both be ~0.25-0.3; if forearm is way off, wrist index is wrong)")

    n = len(keep)
    np.savez_compressed(a.out, kpts=K.astype(np.float16), offsets=np.array(offs, np.int64), names=np.array(keep),
                        width=np.zeros(n, int), height=np.zeros(n, int), fps=np.full(n, 25.0))
    print(f"{n} clips ({len(missing)} missing), {offs[-1]} frames -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
    if missing: print("missing e.g.:", missing[:5])


if __name__ == "__main__":
    main()
