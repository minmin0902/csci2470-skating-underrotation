"""Continuous rotation angle from FineFS 3D skeletons (estimated from single broadcast camera).
For every solo jump: body facing angle per frame (hips+shoulders, top view), find the fast-spin
segment inside the annotated window, measure total degrees turned, compare with judges' marks.
  python rot3d.py --ann ~/skate/FineFS/annotation --skel ~/scratch/FineFS/skeleton --out rot3d.csv
H36M-17 joints: 1 RHip, 4 LHip, 11 LShoulder, 14 RShoulder; z is up.
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

FPS = 25.0


def to_sec(ms):
    m, s = ms.strip().split("-"); return int(m) * 60 + float(s)


def planned_rot(code):
    m = re.match(r"(\d)([A-Za-z]+)", code)
    return None if not m else int(m.group(1)) + (0.5 if m.group(2).startswith("A") else 0.0)


def mark_class(info):
    v = info if isinstance(info, list) else [info]
    s = " ".join(str(x) for x in v)
    if "<<" in s: return "<<"
    if "<" in s: return "<"
    if "q" in s: return "q"
    if "*" in s: return "invalid"
    return "ok"


def yaw_deg(P):
    """facing angle of the body in the floor plane, unwrapped (degrees)"""
    v = (P[:, 4] - P[:, 1]) + (P[:, 11] - P[:, 14])          # right->left across hips + shoulders
    return np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))


def spin_segment(yaw, thr=900.0):
    """longest run of fast turning (|omega| > thr deg/s, 1-frame gaps bridged)"""
    om = np.abs(np.gradient(yaw)) * FPS
    om = np.convolve(om, np.ones(3) / 3, mode="same")
    fast = om > thr
    for i in range(1, len(fast) - 1):                         # bridge single-frame gaps
        if not fast[i] and fast[i - 1] and fast[i + 1]: fast[i] = True
    best, cur = (0, -1), None
    for i, f in enumerate(fast):
        if f and cur is None: cur = i
        if (not f or i == len(fast) - 1) and cur is not None:
            end = i if f else i - 1
            if end - cur > best[1] - best[0]: best = (cur, end)
            cur = None
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=os.path.expanduser("~/skate/FineFS/annotation"))
    ap.add_argument("--skel", default=os.path.expanduser("~/scratch/FineFS/skeleton"))
    ap.add_argument("--out", default="rot3d.csv")
    ap.add_argument("--pad", type=float, default=0.5)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(args.ann, "*.json")), key=lambda p: int(os.path.basename(p)[:-5])):
        sid = os.path.basename(f)[:-5]
        sk = os.path.join(args.skel, f"{sid}.npz")
        if not os.path.exists(sk): continue
        P = np.load(sk)["reconstruction"]
        for ek, e in json.load(open(f)).get("executed_element", {}).items():
            if e.get("coarse_class") != "jump" or e.get("jump_comb") != 0: continue
            p = planned_rot(e["element"])
            if p is None: continue
            try:
                a, b = e["time"].split(","); t0, t1 = to_sec(a) - args.pad, to_sec(b) + args.pad
            except Exception:
                continue
            i0, i1 = max(0, int(t0 * FPS)), min(len(P), int(t1 * FPS) + 1)
            if i1 - i0 < 10: continue
            yaw = yaw_deg(P[i0:i1])
            s, t = spin_segment(yaw)
            if t <= s: continue
            s0, t0_ = max(0, s - 1), min(len(yaw) - 1, t + 1)
            turned = abs(yaw[t0_] - yaw[s0])
            rows.append({"sample": int(sid), "elem": ek, "jump": e["element"], "class": mark_class(e.get("info", 0)),
                         "planned_deg": p * 360, "measured_deg": round(turned), "deficit_deg": round(p * 360 - turned),
                         "spin_s": round((t0_ - s0) / FPS, 2)})
    df = pd.DataFrame(rows); df.to_csv(args.out, index=False)
    print(f"{len(df)} solo jumps measured\n")
    order = ["ok", "q", "<", "<<", "invalid"]
    g = df.groupby("class")["deficit_deg"].describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%"]]
    print("deficit = planned - measured (degrees). Judges: q ~90, < 90-180, << >180")
    print(g.reindex([o for o in order if o in g.index]).round(0))
    print("\nspin segment length (s) by class:"); print(df.groupby("class")["spin_s"].median().round(2))
    try:
        from sklearn.metrics import roc_auc_score
        sub = df[df["class"].isin(["ok", "q", "<", "<<"])]
        y = (sub["class"] != "ok").astype(int)
        print(f"\nAUC  ok vs any under-rotation (score = deficit): {roc_auc_score(y, sub['deficit_deg']):.3f}")
        s2 = df[df["class"].isin(["ok", "<<"])]
        print(f"AUC  ok vs << (downgrade):                    {roc_auc_score((s2['class']=='<<').astype(int), s2['deficit_deg']):.3f}")
    except ImportError:
        print("(sklearn not installed - skip AUC)")


if __name__ == "__main__":
    main()
