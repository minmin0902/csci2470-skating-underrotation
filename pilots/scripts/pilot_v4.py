"""v4 = v3 + fps-independent flip counting (median smoothing 0.04 s, hysteresis +-0.3, state must hold 0.03 s)
 + saves per-frame signal to OUT/sig/*.npz;  --recount re-counts from saved signals (no GPU).
v3 notes:
 fixes : (1) track the same skater frame-to-frame (nearest box), not "biggest box"
         (2) airtime window limited to <= 0.8 s, flips 1-2 frames apart are bridged
 record: per jump, inside the counted airtime window
         double_frac = frames where the skater got 2+ overlapping boxes (motion blur ghost)
         side_frac   = frames side-on (left/right overlap -> no facing info)
         miss_frac   = frames with no usable pose
 truth : planned rotations from the element name, and the actual range implied by the mark
         (none -> p,  q / < -> p-0.5..p,  << -> p-1..p-0.5)
  python pilot_v3.py --clips clips.csv --clip_dir clips --out results_v3
"""
import argparse, os, subprocess
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
import imageio_ffmpeg

LS, RS, LH, RH = 5, 6, 11, 12
DEAD = 0.15


def read_video(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr, fps


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def pose_track(model, frames, save=None, fps=25.0):
    """per frame: facing signal (nan = unusable), n overlapping boxes on the skater"""
    sig, dbl, prev, vw = [], [], None, None
    for i in range(0, len(frames), 32):
        for r in model(frames[i:i + 32], verbose=False):
            if save is not None:
                img = r.plot()
                if vw is None:
                    h, w = img.shape[:2]
                    vw = cv2.VideoWriter(save + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                vw.write(img)
            if r.keypoints is None or len(r.boxes) == 0:
                sig.append(np.nan); dbl.append(0); continue
            boxes = r.boxes.xyxy.cpu().numpy()
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            if prev is None:                                   # first frame: biggest box
                j = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())
            else:                                              # then: nearest to previous skater
                j = int(np.linalg.norm(centers - prev, axis=1).argmin())
            prev = centers[j]
            dbl.append(int(sum(iou(boxes[j], b) > 0.2 for b in boxes)))   # includes itself
            xy = r.keypoints.xy[j].cpu().numpy(); cf = r.keypoints.conf[j].cpu().numpy()
            if min(cf[[LS, RS, LH, RH]]) < 0.3:
                sig.append(np.nan); continue
            torso = np.linalg.norm((xy[LS] + xy[RS]) / 2 - (xy[LH] + xy[RH]) / 2) + 1e-6
            sig.append(((xy[LS, 0] - xy[RS, 0]) + (xy[LH, 0] - xy[RH, 0])) / torso)
    if vw is not None:
        vw.release()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", save + ".tmp.mp4",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", save]); os.remove(save + ".tmp.mp4")
    return np.array(sig), np.array(dbl)


def smooth(sig, fps, win_s=0.04):
    w = max(1, int(round(win_s * fps))) | 1
    if w == 1: return sig.copy()
    out = sig.copy(); h = w // 2
    for t in range(len(sig)):
        seg = sig[max(0, t - h):t + h + 1]; seg = seg[~np.isnan(seg)]
        out[t] = np.median(seg) if len(seg) else np.nan
    return out


def flips(sig, fps=25.0, thr=0.3, hold_s=0.03):
    """sign changes that are clear (|v|>thr) and last >= hold_s; same rule at any fps"""
    sig = smooth(sig, fps); nh = max(1, int(np.ceil(hold_s * fps - 1e-9)))
    idx, state, cand, run, start = [], 0, 0, 0, 0
    for t, v in enumerate(sig):
        if np.isnan(v) or abs(v) <= thr: continue
        s = 1 if v > 0 else -1
        if s == cand: run += 1
        else: cand, run, start = s, 1, t
        if run >= nh and cand != state:
            if state != 0: idx.append(start)
            state = cand
    return idx


def airborne(sig, fps, max_gap_s=0.28, max_air_s=0.8):
    """chains of fast flips (bridging 1-2 lost frames); inside each chain take the
    <=0.8 s window with most flips; return the best window overall"""
    f = flips(sig, fps)
    if len(f) < 2: return 0.0, (0, 0)
    chains, cur = [], [f[0]]
    for a, b in zip(f, f[1:]):
        if (b - a) / fps <= max_gap_s: cur.append(b)
        else: chains.append(cur); cur = [b]
    chains.append(cur)
    best = []
    for ch in chains:
        for i in range(len(ch)):
            w = [x for x in ch[i:] if (x - ch[i]) / fps <= max_air_s]
            if len(w) > len(best): best = w
    if len(best) < 2: return 0.0, (0, 0)
    return len(best) / 2.0, (best[0], best[-1])


def truth(planned, mark):
    m = str(mark)
    if "<<" in m: return "<<", {planned - 1.0, planned - 0.5}
    if "<" in m or "q" in m: return ("<" if "<" in m else "q"), {planned - 0.5, planned}
    return "ok", {planned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips.csv"); ap.add_argument("--clip_dir", default="clips")
    ap.add_argument("--model", default="yolo11x-pose.pt"); ap.add_argument("--out", default="results_v3")
    ap.add_argument("--videos", type=int, default=8)
    ap.add_argument("--recount", action="store_true", help="reuse OUT/sig/*.npz, skip pose")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "sig"), exist_ok=True)
    model = None if args.recount else YOLO(args.model)
    clips = pd.read_csv(args.clips, comment="#", keep_default_na=False)
    rows = []
    for k, c in clips.iterrows():
        path = os.path.join(args.clip_dir, f"{c['name']}.mp4")
        npz = os.path.join(args.out, "sig", f"{c['name']}.npz")
        if args.recount:
            if not os.path.exists(npz): continue
            z = np.load(npz); sig, dbl, fps = z["sig"], z["dbl"], float(z["fps"])
        else:
            if not os.path.exists(path): continue
            frames, fps = read_video(path)
            save = os.path.join(args.out, f"{c['name']}_pose_web.mp4") if k < args.videos else None
            sig, dbl = pose_track(model, frames, save, fps)
            np.savez(npz, sig=sig, dbl=dbl, fps=fps)
        est, (a, b) = airborne(sig, fps)
        p = float(c["rotations"]); cls, ok_set = truth(p, c.get("mark", ""))
        lo, hi = (a, b + 1) if b > a else (0, len(sig))
        w_sig, w_dbl = sig[lo:hi], dbl[lo:hi]
        rows.append({"clip": c["name"], "jump": c["jump"], "mark": c.get("mark", ""), "class": cls,
                     "planned": p, "est": est, "correct": est in ok_set, "exact_vs_planned": est == p,
                     "air_s": round((b - a) / fps, 2),
                     "double_frac": round(float(np.mean(w_dbl >= 2)), 2),
                     "side_frac": round(float(np.mean(np.abs(w_sig) <= DEAD)), 2),
                     "miss_frac": round(float(np.mean(np.isnan(w_sig))), 2)})
        t = np.arange(len(sig)) / fps
        plt.figure(figsize=(8, 2.5)); plt.plot(t, sig, ".-"); plt.axhline(0, color="gray", lw=.5)
        for tt in np.where(dbl >= 2)[0]: plt.axvline(tt / fps, color="red", alpha=.15)
        if b > a: plt.axvspan(a / fps, b / fps, color="orange", alpha=.3)
        plt.title(f"{c['name']} {c['jump']} {c.get('mark','')}: est {est} (orange=air window, red=double box)", fontsize=8)
        plt.xlabel("seconds"); plt.tight_layout(); plt.savefig(os.path.join(args.out, f"{c['name']}.png"), dpi=110); plt.close()
        print(f"{c['name']:15s} {c['jump']:5s} {str(c.get('mark','')):6s} est={est:4.1f} ok={sorted(ok_set)}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out, "results.csv"), index=False)
    if not len(df): return
    print("\n=== SUMMARY v4 (original 25fps) ===")
    print(f"clips {len(df)} | correct (mark-aware): {df.correct.mean():.0%} | exact vs planned: {df.exact_vs_planned.mean():.0%} | mean air window {df.air_s.mean():.2f}s")
    print("\nby class:"); print(df.groupby("class").agg(n=("clip", "size"), correct=("correct", "mean")).round(2))
    print("\ncamera-limit indicators inside the air window (wrong vs right):")
    print(df.groupby("correct")[["double_frac", "side_frac", "miss_frac", "air_s"]].mean().round(2))
    print(); print(df.drop(columns=["exact_vs_planned"]).to_string(index=False))


if __name__ == "__main__":
    main()
