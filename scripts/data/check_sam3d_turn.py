"""Quick check of the SAM 3D Body pilot without running the model again.

The yaw saved by extract_3d_sam3db.py came out as 0 for every clip (pred_global_rots[0] doesn't change),
so here we get the facing direction from the saved 3D keypoints instead:
the left-right hip line and the left-right shoulder line, turned around the camera's vertical (y) axis.

  python scripts/data/check_sam3d_turn.py
"""
import glob, os, sys
import numpy as np, pandas as pd

d = os.path.expanduser("~/skate/data")
J = sys.argv[1] if len(sys.argv) > 1 else f"{d}/joints3d_sam3db"
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 9, 10        # MHR70 order (first 17 are like COCO but hips at 9/10)


def max_turn(k, a, b, w=20):
    v = k[:, a] - k[:, b]
    y = np.arctan2(v[:, 2], v[:, 0]); y = y[~np.isnan(y)]
    if len(y) <= w: return np.nan
    y = np.degrees(np.unwrap(y))
    return float(np.max(np.abs(y[w:] - y[:-w])))


files = sorted(glob.glob(f"{J}/*.npz"))
z = np.load(files[0])
print("files", len(files), "| kp3d", z["kp3d"].shape, "| orient std", np.nanstd(z["orient"], axis=0).max().round(4))
k = z["kp3d"][~np.isnan(z["kp3d"][:, 0, 0])][0]
print("first frame, joints 0-12 (x y z):"); print(np.round(k[:13], 2))

c = pd.read_csv(f"{d}/clips.csv", keep_default_na=False).set_index("name")
rows = []
for f in files:
    n = os.path.basename(f)[:-4]; k = np.load(f)["kp3d"]; r = c.loc[n]
    rows.append((n, float(r["rotations"]), r["label"], max_turn(k, L_HIP, R_HIP), max_turn(k, L_SH, R_SH)))
df = pd.DataFrame(rows, columns=["name", "rot", "label", "hips", "shoulders"])
for p in ["hips", "shoulders"]: df[p] = df[p] / (df.rot * 360)

print("\nclean jumps: turned / planned in 0.8 s (1.0 = perfect)")
print(df[df.label == "ok"].groupby("rot")[["hips", "shoulders"]].median().round(2))
print("\nok vs under-rotated (median ratio)")
print(df.groupby(df.label.map(lambda s: "ok" if s == "ok" else "under"))[["hips", "shoulders"]].median().round(2))
df.to_csv(f"{J}/turn_check_kp3d.csv", index=False)
