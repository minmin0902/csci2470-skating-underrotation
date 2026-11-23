"""v2: original 25fps only. Count rotations only inside the fast-spinning burst (= airtime).
In the air a skater turns ~4-5 rev/s -> left/right flips every ~3 frames;
approach turns/steps are much slower, so we keep only the longest chain of FAST flips.
Also saves skeleton-overlay videos for the first N clips so we can see what went wrong.
  python pilot_v2.py --clips clips.csv --clip_dir clips --out results_v2
"""
import argparse, os
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

LS, RS, LH, RH = 5, 6, 11, 12


def read_video(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr, fps


def pose(model, frames, save=None, fps=25.0):
    sig, vw = [], None
    for i in range(0, len(frames), 32):
        for r in model(frames[i:i + 32], verbose=False):
            if save is not None:
                img = r.plot()
                if vw is None:
                    h, w = img.shape[:2]
                    vw = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                vw.write(img)
            if r.keypoints is None or len(r.boxes) == 0:
                sig.append(np.nan); continue
            a = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()
            j = int(a.argmax())
            xy = r.keypoints.xy[j].cpu().numpy(); cf = r.keypoints.conf[j].cpu().numpy()
            if min(cf[[LS, RS, LH, RH]]) < 0.3:
                sig.append(np.nan); continue
            torso = np.linalg.norm((xy[LS] + xy[RS]) / 2 - (xy[LH] + xy[RH]) / 2) + 1e-6
            sig.append(((xy[LS, 0] - xy[RS, 0]) + (xy[LH, 0] - xy[RH, 0])) / torso)
    if vw is not None: vw.release()
    return np.array(sig)


def flips(sig, dead=0.15):
    """frame indices where the facing sign changes (side-on / missing frames skipped)"""
    idx, prev = [], 0
    for t, v in enumerate(sig):
        if np.isnan(v) or abs(v) <= dead: continue
        s = 1 if v > 0 else -1
        if prev and s != prev: idx.append(t)
        prev = s
    return idx


def airborne_count(sig, fps, max_gap_s=0.2):
    """longest chain of flips spaced <= max_gap_s apart -> rotations = flips/2"""
    f = flips(sig)
    if not f: return 0.0, (0, 0), 0
    best, cur = [f[0]], [f[0]]
    for a, b in zip(f, f[1:]):
        cur = cur + [b] if (b - a) / fps <= max_gap_s else [b]
        if len(cur) > len(best): best = cur
    n = len(best) if len(best) > 1 else 0
    return n / 2.0, (best[0], best[-1]), len(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips.csv"); ap.add_argument("--clip_dir", default="clips")
    ap.add_argument("--model", default="yolo11x-pose.pt"); ap.add_argument("--out", default="results_v2")
    ap.add_argument("--videos", type=int, default=8, help="save overlay video for first N clips")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.model)
    clips = pd.read_csv(args.clips, comment="#", keep_default_na=False)
    rows = []
    for k, c in clips.iterrows():
        path = os.path.join(args.clip_dir, f"{c['name']}.mp4")
        if not os.path.exists(path): continue
        frames, fps = read_video(path)
        save = os.path.join(args.out, f"{c['name']}_pose.mp4") if k < args.videos else None
        sig = pose(model, frames, save, fps)
        est, (a, b), n_all = airborne_count(sig, fps)
        true = float(c["rotations"])
        rows.append({"clip": c["name"], "jump": c["jump"], "mark": c.get("mark", ""), "true_rot": true,
                     "est_rot": est, "error": est - true, "all_flips": n_all,
                     "burst_s": round((b - a) / fps, 2), "pose_ok": round(float(np.mean(~np.isnan(sig))), 2)})
        t = np.arange(len(sig)) / fps
        plt.figure(figsize=(8, 2.5)); plt.plot(t, sig, ".-"); plt.axhline(0, color="gray", lw=.5)
        if b > a: plt.axvspan(a / fps, b / fps, color="orange", alpha=.3)
        plt.title(f"{c['name']} {c['jump']} {c.get('mark','')}: est {est} vs true {true} (orange = counted burst)", fontsize=8)
        plt.xlabel("seconds"); plt.tight_layout(); plt.savefig(os.path.join(args.out, f"{c['name']}.png"), dpi=110); plt.close()
        print(f"{c['name']:15s} {c['jump']:5s} {str(c.get('mark','')):6s} est={est:4.1f} true={true} all_flips={n_all}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out, "results.csv"), index=False)
    if len(df):
        df["abs_err"] = df["error"].abs()
        print("\n=== SUMMARY (original 25fps) ===")
        print(f"clips: {len(df)}  exact: {(df.abs_err < .25).mean():.0%}  within half-turn: {(df.abs_err <= .5).mean():.0%}  mean |err|: {df.abs_err.mean():.2f} turns")
        print(f"bias (est-true): {df.error.mean():+.2f}  -> + means overcount, - means undercount")
        print(df[["clip", "jump", "mark", "true_rot", "est_rot", "all_flips", "burst_s", "pose_ok"]].to_string(index=False))


if __name__ == "__main__":
    main()
