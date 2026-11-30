"""Load the packed dataset (dataset/ours/<joints file> + dataset/ours/clips.csv). No Oscar needed.

  from dataset import load_dataset
  train = load_dataset("train")                                # final 2D joints (joints_25fps_final.npz)
  train3d = load_dataset("train", joints="joints3d_sam3db.npz")  # final 3D joints
  x = train[0]["kpts"]                   # (frames, 17, 3): x, y, confidence (3D files: x, y, z)

Give just the file name: it is looked up in dataset/ours/ first, then dataset/ours/ablation/
(older joints files we only keep for the comparison table).
  y = train[0]["label"]                  # 'ok' / 'q' / '<' / '<<'

By default '*' invalid jumps are dropped (their real rotation is unknown).
Coordinates are raw pixels; normalising (e.g. by hip center and torso length) is up to each model.
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "ours")
SUBDIRS = ("", "ablation")                  # where joints files are looked up, in this order


def joints_path(joints, root=ROOT):
    """File name (e.g. 'joints_25fps_rtm.npz') -> full path, searching dataset/ours/ then dataset/ours/ablation/."""
    if os.path.isabs(joints) and os.path.exists(joints): return joints
    for d in SUBDIRS:
        p = os.path.join(root, d, joints)
        if os.path.exists(p): return p
    have = sorted(f for d in SUBDIRS if os.path.isdir(os.path.join(root, d))
                  for f in os.listdir(os.path.join(root, d)) if f.endswith(".npz"))
    raise FileNotFoundError(f"{joints} not in dataset/ours/ or dataset/ours/ablation/ (have: {', '.join(have)})")


def load_dataset(split=None, root=ROOT, drop_invalid=True, joints="joints_25fps_final.npz"):
    z = np.load(joints_path(joints, root))
    kpts, offs = z["kpts"], z["offsets"]
    idx = {n: i for i, n in enumerate(z["names"])}
    clips = pd.read_csv(os.path.join(root, "clips.csv"), keep_default_na=False)
    if split: clips = clips[clips["split"] == split]
    if drop_invalid: clips = clips[clips["invalid"] == 0]
    clips = clips[clips["name"].isin(idx)]
    out = []
    for r in clips.to_dict("records"):
        i = idx[r["name"]]
        r["kpts"] = kpts[offs[i]:offs[i + 1]].astype(np.float32)
        r["width"], r["height"], r["fps"] = int(z["width"][i]), int(z["height"][i]), float(z["fps"][i])
        out.append(r)
    return out


if __name__ == "__main__":
    import collections
    for s in ("train", "test"):
        d = load_dataset(s)
        print(s, len(d), dict(collections.Counter(r["label"] for r in d)),
              "frames median", int(np.median([len(r["kpts"]) for r in d])))
