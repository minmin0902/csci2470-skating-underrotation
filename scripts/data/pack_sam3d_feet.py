"""Pack the SAM 3D Body joints again, this time WITH the feet: 17 COCO joints + big toe, small toe, heel of each foot.

The judges decide under-rotation from where the blade points at the landing, but our 17 joints stop at the ankle.
SAM 3D Body gave 70 joints and we only kept 17 (pack_sam3d.py), so the feet are already in the per-clip files.
Joints 0-16 are the same as joints3d_sam3db.npz; 17-19 = left big toe, small toe, heel; 20-22 = right.

  source ~/sam3d_env/bin/activate        (or any env with numpy + pandas)
  python scripts/data/pack_sam3d_feet.py                                   # solo jumps  -> dataset/ours/joints3d_sam3db_feet.npz
  python scripts/data/pack_sam3d_feet.py --csv dataset/ours/clips_combos.csv --src ~/skate/data/joints3d_sam3db_combos \
         --out dataset/ours/joints3d_sam3db_combos_feet.npz                # combinations
  --all keeps all 70 joints (name the files ..._all.npz); bigru_feet.py --variants 17 23 70 compares them.
"""
import argparse, os
import numpy as np, pandas as pd
from pack_sam3d import MHR_TO_COCO

FEET = [15, 16, 17, 18, 19, 20]          # MHR70: left big toe, left small toe, left heel, right big toe, right small toe, right heel
R_HAND, L_HAND, REST = list(range(21, 41)), list(range(42, 62)), list(range(63, 70))   # fingers (the wrists 41 / 62 are already in the 17), other body points


def flip_all(K):
    """left <-> right partner of every joint for --all (17 + feet + right fingers + left fingers + the last 7).
    The last 7 are not documented in our code, so we find their side from the data: a joint closer to the left
    shoulder is a left joint, and its partner is the right joint that sits at the same distance from its own shoulder."""
    flip = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15] + [20, 21, 22, 17, 18, 19] + list(range(43, 63)) + list(range(23, 43))
    d = lambda i, j: float(np.nanmedian(np.linalg.norm(K[:, i] - K[:, j], axis=-1)))
    idx = list(range(63, 70)); dl, dr = [d(i, 5) for i in idx], [d(i, 6) for i in idx]
    left = [i for i, a, b in zip(idx, dl, dr) if b - a > 0.05]; right = [i for i, a, b in zip(idx, dl, dr) if a - b > 0.05]
    pair = {i: i for i in idx}
    for i in left:
        if right:
            j = min(right, key=lambda j: abs(d(i, 5) - d(j, 6)) + abs(d(i, 7) - d(j, 8))); right.remove(j); pair[i], pair[j] = j, i
    print("last 7 joints, left<->right partners:", {i - 63: pair[i] - 63 for i in idx}, "(same number = on the middle line)")
    print(f"finger check: right index-0 to right wrist {d(23, 10):.2f} m, left index-0 to left wrist {d(43, 9):.2f} m (should be equal and small)")
    return np.array(flip + [pair[i] for i in idx])


def main():
    here = os.path.dirname(os.path.abspath(__file__)); d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(here, "..", "..", "dataset", "ours", "clips.csv"))
    ap.add_argument("--src", default=f"{d}/joints3d_sam3db")
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "dataset", "ours", "joints3d_sam3db_feet.npz"))
    ap.add_argument("--all", action="store_true", help="keep all 70 joints: the 23 first, then the fingers of both hands and 7 more body points")
    a = ap.parse_args()
    order = MHR_TO_COCO + FEET + (R_HAND + L_HAND + REST if a.all else [])
    keep, parts, offs, missing = [], [], [0], []
    for n in pd.read_csv(a.csv, keep_default_na=False)["name"]:
        p = os.path.join(a.src, f"{n}.npz")
        if not os.path.exists(p): missing.append(n); continue
        k = np.load(p)["kp3d"][:, order]
        parts.append(k.astype(np.float16)); offs.append(offs[-1] + len(k)); keep.append(n)
    K = np.concatenate(parts).astype(np.float32)

    # check that the feet are where we think: each foot joint should be close to its own ankle, far from the other one
    dist = lambda i, j: np.nanmedian(np.linalg.norm(K[:, i] - K[:, j], axis=-1))
    for name, i in zip(["L big toe", "L small toe", "L heel", "R big toe", "R small toe", "R heel"], range(17, 23)):
        print(f"{name:12s} to left ankle {dist(i, 15):.2f} m, to right ankle {dist(i, 16):.2f} m")
    print(f"heel to big toe: left {dist(19, 17):.2f} m, right {dist(22, 20):.2f} m  (a foot is ~0.2-0.25 m)")
    n = len(keep)
    extra = {"flip": flip_all(K)} if a.all else {}
    np.savez_compressed(a.out, kpts=K.astype(np.float16), offsets=np.array(offs, np.int64), names=np.array(keep),
                        width=np.zeros(n, int), height=np.zeros(n, int), fps=np.full(n, 25.0), **extra)
    print(f"{n} clips ({len(missing)} missing), {offs[-1]} frames, {K.shape[1]} joints -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
