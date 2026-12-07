"""Do more frames help us follow the rotation? Count the turns of the hips at 25 fps and at 50 fps (and 100 fps).

Why: on fully rotated jumps, the turns counted from the 25 fps joints match the planned rotations for only about
half of the clips. One reason: when the pose model swaps left and right, the hip line jumps by 180 degrees. At
25 fps a real step is up to ~90 degrees, so a swap (+90 -> -90) looks like a normal step the other way. At 50 fps
a real step is ~45 degrees and a swap shows -135, so it can be seen and fixed.

Uses dataset/ours/joints3d_land100.npz (pack_landing.py): 97 frames per clip = flight peak - 6 ... + 19 frames.
We count the turns from the start of that window to 7 frames after the peak (the second half of the flight),
only on jumps the judges marked as fully rotated, and look at how well the count follows the planned rotations.

  python scripts/data/turn_check.py
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "..", "..", "dataset", "ours")
LHIP, RHIP = 11, 12


def steps(k):
    v = k[:, LHIP] - k[:, RHIP]; ang = np.arctan2(v[:, 2], v[:, 0]); d = np.diff(ang)
    return (d + np.pi) % (2 * np.pi) - np.pi


def fix(d, wrong_deg, max_deg):
    """undo left/right swaps: a big step against the spin direction, or a step bigger than a body can turn"""
    big = np.abs(d) > 0.15
    s = np.sign(np.median(d[big])) if big.any() else 1.0
    d = d.copy()
    bad = ((np.sign(d) != s) & (np.abs(d) > np.radians(wrong_deg))) | (np.abs(d) > np.radians(max_deg))
    d[bad] = d[bad] - np.sign(d[bad]) * np.pi
    d[bad & (np.sign(d) != s) & (np.abs(d) > np.radians(wrong_deg))] += s * np.pi
    return d


def main():
    z = np.load(os.path.join(OURS, "joints3d_land100.npz"))
    K, D, offs = z["kpts"], z["done"], z["offsets"]
    clips = pd.read_csv(os.path.join(OURS, "clips.csv"), keep_default_na=False).set_index("name")
    rows = []
    for i, n in enumerate(z["names"]):
        if n not in clips.index or clips.loc[n, "label"] != "ok": continue
        k = K[offs[i]:offs[i + 1]].astype(np.float64); d = D[offs[i]:offs[i + 1]]
        end = min(len(k) - 1, (int(z["peak"][i]) - int(z["start"][i]) + 7) * 4)      # 7 frames after the peak, in 100 fps frames
        if end < 16: continue
        r = dict(name=n, rot=float(clips.loc[n, "rotations"]))
        for fps, st, wrong, mx in [(25, 4, 30, 181), (50, 2, 30, 110), (100, 1, 20, 70)]:
            idx = np.arange(0, end + 1, st)
            if not d[idx].all() or np.isnan(k[idx][:, [LHIP, RHIP]]).any(): continue
            s = steps(k[idx])
            r[f"{fps} raw"] = abs(s.sum()) / (2 * np.pi); r[f"{fps} fixed"] = abs(fix(s, wrong, mx).sum()) / (2 * np.pi)
            r[f"{fps} swaps"] = float(((np.sign(s) != np.sign(np.median(s))) & (np.abs(s) > np.radians(wrong))).any())
        rows.append(r)
    t = pd.DataFrame(rows)
    print(f"fully rotated jumps with a landing window: {len(t)}; with 50 fps joints: {t.get('50 raw', pd.Series(dtype=float)).notna().sum()}, "
          f"with 100 fps joints: {t.get('100 raw', pd.Series(dtype=float)).notna().sum()}")
    for fps in (50, 100):
        if f"{fps} raw" not in t or t[f"{fps} raw"].notna().sum() < 200: continue
        s = t[t[f"{fps} raw"].notna()]
        print(f"\nSame {len(s)} jumps, turns counted in the second half of the flight (more planned rotations should give more turns):")
        print(f"{'':22s}{'follows the planned rotations (correlation)':>45s}{'clips with a step against the spin':>38s}{'spread inside one jump type':>30s}")
        for name in [c for c in ("25 raw", "25 fixed", "50 raw", "50 fixed", "100 raw", "100 fixed") if c in s and int(c.split()[0]) <= fps]:
            f = int(name.split()[0]); spread = s.groupby("rot")[name].apply(lambda x: x.quantile(.75) - x.quantile(.25)).mean()
            print(f"{name + ' fps' if 0 else name.replace(' ', ' fps, '):22s}{np.corrcoef(s.rot, s[name])[0, 1]:45.2f}{s[f'{f} swaps'].mean():38.0%}{spread:30.2f}")
        print("median turns by planned rotations:")
        print(s.groupby("rot")[[c for c in s.columns if c.endswith(("raw", "fixed")) and int(c.split()[0]) <= fps]].median().round(2).assign(jumps=s.groupby("rot").size()).to_string())
    print("\nHow to read: the window is the same length for every jump, so look at the spread and at the steps against the spin."
          "\nIf 50 fps gives a clearly smaller spread and more turns for the fast jumps (3.5, 4) than 25 fps, more frames help us"
          "\nfollow the rotation, and the first half of the flight is worth extracting too. If not, the frame rate is not the problem.")

if __name__ == "__main__":
    main()
