"""Single-camera jump rotation pilot.

For each jump clip: make phone-like degraded versions, run 2D pose on every frame,
and count rotations from how often the skater's shoulders/hips swap left-right.

  python pilot_v1.py --clips clips.csv --clip_dir clips --out results

Rotation signal (per frame):
  s = (L_shoulder.x - R_shoulder.x) + (L_hip.x - R_hip.x), divided by torso length
  facing camera -> s > 0, back to camera -> s < 0, side-on -> s ~ 0
  so one full turn = 2 sign changes  ->  rotations ~= sign_changes / 2
"""
import argparse, os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

# COCO-17 keypoint ids
LS, RS, LH, RH = 5, 6, 11, 12


# ---------- phone-like degradations ----------
def drop_fps(frames, fps, k):
    """keep every k-th frame (25fps -> 12.5 / 6.25 fps)"""
    return frames[::k], fps / k


def motion_blur(frames, ksize=15):
    kern = np.zeros((ksize, ksize), np.float32)
    kern[ksize // 2, :] = 1.0 / ksize          # horizontal smear (skater moves sideways)
    return [cv2.filter2D(f, -1, kern) for f in frames]


def low_res(frames, scale=0.25):
    h, w = frames[0].shape[:2]
    return [cv2.resize(cv2.resize(f, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA),
                       (w, h), interpolation=cv2.INTER_LINEAR) for f in frames]


CONDITIONS = {
    "original":  lambda fr, fps: (fr, fps),
    "fps_half":  lambda fr, fps: drop_fps(fr, fps, 2),
    "fps_quarter": lambda fr, fps: drop_fps(fr, fps, 4),
    "blur":      lambda fr, fps: (motion_blur(fr), fps),
    "low_res":   lambda fr, fps: (low_res(fr), fps),
}


# ---------- pose + rotation counting ----------
def read_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def pose_signal(model, frames):
    """returns per-frame left-right signal (nan when no confident skater)"""
    sig = []
    for i in range(0, len(frames), 32):
        for r in model(frames[i:i + 32], verbose=False):
            if r.keypoints is None or len(r.boxes) == 0:
                sig.append(np.nan); continue
            areas = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()
            j = int(areas.argmax())                       # biggest person = skater
            xy = r.keypoints.xy[j].cpu().numpy()
            cf = r.keypoints.conf[j].cpu().numpy()
            if min(cf[[LS, RS, LH, RH]]) < 0.3:
                sig.append(np.nan); continue
            torso = np.linalg.norm((xy[LS] + xy[RS]) / 2 - (xy[LH] + xy[RH]) / 2) + 1e-6
            sig.append(((xy[LS, 0] - xy[RS, 0]) + (xy[LH, 0] - xy[RH, 0])) / torso)
    return np.array(sig)


def count_rotations(sig, dead=0.15):
    """count sign changes, ignoring tiny wiggles near 0 (side-on frames)"""
    s = sig[~np.isnan(sig)]
    signs = [1 if v > dead else -1 for v in s if abs(v) > dead]
    changes = sum(a != b for a, b in zip(signs, signs[1:]))
    return changes / 2.0, len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips.csv")
    ap.add_argument("--clip_dir", default="clips")
    ap.add_argument("--model", default="yolo11x-pose.pt")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = YOLO(args.model)
    clips = pd.read_csv(args.clips, comment="#", skipinitialspace=True)
    rows = []
    for _, c in clips.iterrows():
        path = os.path.join(args.clip_dir, f"{c['name']}.mp4")
        if not os.path.exists(path):
            print("missing", path); continue
        frames, fps = read_video(path)
        fig, ax = plt.subplots(len(CONDITIONS), 1, figsize=(8, 2 * len(CONDITIONS)), sharex=True)
        for k, (cond, fn) in enumerate(CONDITIONS.items()):
            fr, f2 = fn(frames, fps)
            sig = pose_signal(model, fr)
            est, n_ok = count_rotations(sig)
            rows.append({"clip": c["name"], "jump": c["jump"], "true_rot": c["rotations"],
                         "condition": cond, "fps": round(f2, 1), "frames": len(fr),
                         "frames_with_pose": n_ok, "est_rot": est,
                         "error": est - c["rotations"]})
            t = np.arange(len(sig)) / f2
            ax[k].plot(t, sig, ".-"); ax[k].axhline(0, color="gray", lw=0.5)
            ax[k].set_ylabel(cond, fontsize=8)
            ax[k].set_title(f"{cond}: est {est} vs true {c['rotations']}", fontsize=8)
            print(f"{c['name']:15s} {cond:12s} fps={f2:5.1f} est={est:4.1f} true={c['rotations']}", flush=True)
        ax[-1].set_xlabel("seconds")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, f"{c['name']}.png"), dpi=110); plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "results.csv"), index=False)
    if len(df):
        df["abs_err"] = df["error"].abs()
        df["exact"] = df["abs_err"] < 0.25
        print("\n=== SUMMARY (per condition) ===")
        print(df.groupby("condition")[["abs_err", "exact"]].mean().round(2)
              .rename(columns={"abs_err": "mean |error| (turns)", "exact": "exact-count rate"}))


if __name__ == "__main__":
    main()
