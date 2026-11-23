"""Load the packed dataset (dataset/joints_25fps.npz + dataset/clips.csv). No Oscar needed.

  from dataset import load_dataset
  train = load_dataset("train")          # list of dicts
  x = train[0]["kpts"]                   # (frames, 17, 3): x, y, confidence
  y = train[0]["label"]                  # 'ok' / 'q' / '<' / '<<'

By default '*' invalid jumps are dropped (their real rotation is unknown).
Coordinates are raw pixels; normalising (e.g. by hip center and torso length) is up to each model.
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")


def load_dataset(split=None, root=ROOT, drop_invalid=True, joints="joints_25fps.npz"):
    """joints="joints_rife100_test.npz" gives the same test jumps with RIFE 100 fps joints."""
    z = np.load(os.path.join(root, joints))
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
