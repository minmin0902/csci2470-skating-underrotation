"""Split every combination clip into one clip per jump, using the 3D joints (no video needed).

A combination has one time range for all its jumps. To find each jump we look for the fast body rotation:
  1. yaw of the hip line and of the shoulder line in every frame (x-z plane, y is vertical), turn per frame
  2. R(t) = how far the body turns in the 13 frames (0.5 s) around frame t
  3. the n highest peaks of R that are at least 12 frames apart = the n jumps, in time order
  4. jump i keeps the frames from the end of jump i-1's flight to the start of jump i+1's flight
     (so its own take-off, flight and landing, but not the neighbours' flights), at most 50 frames each side
A combination is skipped if a peak shows less than 15% of the turns that jump should have (e.g. 3T: 3 turns). At 25 fps
the joints only show about 60% of the real turns (fast spins alias), so this only removes clips with no clear peak.

  python scripts/data/split_combos.py      # dataset/ours/joints3d_sam3db_combos.npz -> ..._combos_split.npz + clips_combos_split.csv
"""
import argparse, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "dataset", "ours")
WIN, SEP, SIDE = 6, 12, 50       # half window for R, min frames between two jumps, max frames kept each side
HALF_FLIGHT = 7                  # frames of a neighbour's flight to cut off on each side of its peak


def jump_turns(code):
    """'3Lz+1Eu+3S' -> [3, 0.5, 3] (axel adds half a turn, euler is half a loop)"""
    out = []
    for p in code.split("+"):
        m = re.match(r"(\d)(Eu|A|T|S|Lo|F|Lz)", p)
        if m: out.append(0.5 if m.group(2) == "Eu" else int(m.group(1)) + (0.5 if m.group(2) == "A" else 0))
    return out


def turn_per_frame(k):
    """k (T,17,3) COCO joints -> signed turns per frame (T,), 0 where joints are missing"""
    w = []
    for a, b in ((11, 12), (5, 6)):                      # hips, shoulders
        v = k[:, a] - k[:, b]
        yaw = np.arctan2(v[:, 2], v[:, 0])
        d = np.diff(yaw, prepend=yaw[:1]); d = (d + np.pi) % (2 * np.pi) - np.pi
        w.append(d / (2 * np.pi))
    w = np.stack(w); n = np.isfinite(w).sum(0)
    return np.nan_to_num(w).sum(0) / np.maximum(n, 1)


def find_jumps(k, n):
    """-> frame of each of the n jumps (sorted), and how many turns each one shows"""
    w = turn_per_frame(k.astype(np.float32))
    c = np.concatenate([[0], np.cumsum(w)])
    t = np.arange(len(w)); lo, hi = np.clip(t - WIN, 0, len(w)), np.clip(t + WIN + 1, 0, len(w))
    R = np.abs(c[hi] - c[lo]); left = R.copy(); peaks = []
    for _ in range(n):
        p = int(np.argmax(left)); peaks.append(p)
        left[max(0, p - SEP):p + SEP + 1] = -1
    peaks = sorted(peaks)
    return peaks, [float(R[p]) for p in peaks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default=os.path.join(ROOT, "joints3d_sam3db_combos.npz"))
    ap.add_argument("--csv", default=os.path.join(ROOT, "clips_combos.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "joints3d_sam3db_combos_split.npz"))
    ap.add_argument("--csv_out", default=os.path.join(ROOT, "clips_combos_split.csv"))
    ap.add_argument("--min_turn", type=float, default=0.15, help="skip the combination if a jump shows less than this share of its turns")
    a = ap.parse_args()

    z = np.load(a.joints); kpts, offs = z["kpts"], z["offsets"]; idx = {n: i for i, n in enumerate(z["names"])}
    c = pd.read_csv(a.csv, keep_default_na=False); c = c[c["name"].isin(idx)]
    rows, parts, n_bad, why, ratio, gap = [], [], 0, [], [], []
    for r in c.to_dict("records"):
        k = kpts[offs[idx[r["name"]]]:offs[idx[r["name"]] + 1]]
        turns, labels = jump_turns(r["jump"]), r["labels"].split("|")
        codes = [p for p in r["jump"].split("+") if re.match(r"\d(Eu|A|T|S|Lo|F|Lz)", p)]
        if len(turns) != len(labels) or len(k) < SEP * len(turns) + 2 * WIN:
            n_bad += 1; why.append("labels/jumps differ or clip too short"); continue
        peaks, seen = find_jumps(k, len(turns))
        if min(s / t for s, t in zip(seen, turns)) < a.min_turn:
            n_bad += 1; why.append("a jump shows too little rotation"); continue
        ratio += [s / t for s, t in zip(seen, turns)]; gap += list(np.diff(peaks))
        for i, (p, lab, code, tn) in enumerate(zip(peaks, labels, codes, turns)):
            s = max(0, p - SIDE, peaks[i - 1] + HALF_FLIGHT if i else 0)
            e = min(len(k), p + SIDE + 1, peaks[i + 1] - HALF_FLIGHT + 1 if i + 1 < len(peaks) else len(k))
            parts.append(k[s:e])
            rows.append({"name": f"{r['name']}_j{i + 1}", "sample": r["sample"], "split": r["split"], "start": s, "end": e,
                         "pad": 0, "jump": code, "rotations": tn, "mark": "", "label": lab, "invalid": r["invalid"],
                         "combo": r["name"], "peak": p, "turns_seen": round(seen[i], 2)})
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])]); n = len(rows)
    np.savez_compressed(a.out, kpts=np.concatenate(parts).astype(np.float16), offsets=offsets,
                        names=np.array([r["name"] for r in rows]), width=np.zeros(n, int), height=np.zeros(n, int), fps=np.full(n, 25.0))
    d = pd.DataFrame(rows); d.to_csv(a.csv_out, index=False)
    ok = d[d["invalid"] == 0]
    print(f"{len(c) - n_bad} of {len(c)} combinations split -> {n} jumps, {int((ok.label != 'ok').sum())} under-rotated "
          f"({dict(ok.label.value_counts())})")
    print(f"skipped {n_bad}: {dict(pd.Series(why).value_counts()) if why else {}}")
    print(f"turns seen / turns expected: median {np.median(ratio):.2f} (10%-90%: {np.percentile(ratio, 10):.2f}-{np.percentile(ratio, 90):.2f})")
    print(f"frames between two jumps: median {np.median(gap):.0f} (10%-90%: {np.percentile(gap, 10):.0f}-{np.percentile(gap, 90):.0f})")
    print(f"clip length: median {int(np.median([len(p) for p in parts]))} frames  ->  {a.out}, {a.csv_out}")


if __name__ == "__main__":
    main()
