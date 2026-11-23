"""2D joints for every jump clip (YOLO11x-pose) -> one .npz per clip. This is the model input.

  python scripts/data/extract_joints.py --csv ~/skate/data/clips.csv \
         --clip_dir ~/skate/data/clips --out ~/skate/data/joints

Each file  joints/<name>.npz :
  kpts  (T, 17, 3)  x, y in pixels and confidence for the 17 COCO joints; NaN when no person was found
  box   (T, 4)      skater box x1, y1, x2, y2 (NaN when missing)
  fps, width, height
Joint order (COCO): 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows, 9-10 wrists,
                    11-12 hips, 13-14 knees, 15-16 ankles  (odd = left, even = right)
Skater choice is the same as pilot_v4: biggest box in the first frame, then the nearest box.
Clips that already have a file are skipped, so the job can be re-run.
"""
import argparse, os
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO


def read_video(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr, fps


def track(model, frames, batch=32):
    T = len(frames)
    kpts = np.full((T, 17, 3), np.nan, np.float32); box = np.full((T, 4), np.nan, np.float32)
    prev, t = None, 0
    for i in range(0, T, batch):
        for r in model(frames[i:i + batch], verbose=False):
            if r.keypoints is not None and len(r.boxes) > 0:
                b = r.boxes.xyxy.cpu().numpy(); c = (b[:, :2] + b[:, 2:]) / 2
                if prev is None: j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
                else: j = int(np.linalg.norm(c - prev, axis=1).argmin())
                prev = c[j]; box[t] = b[j]
                kpts[t, :, :2] = r.keypoints.xy[j].cpu().numpy()
                kpts[t, :, 2] = r.keypoints.conf[j].cpu().numpy()
            t += 1
    return kpts, box


def main():
    ap = argparse.ArgumentParser()
    d = os.path.expanduser("~/skate/data")
    ap.add_argument("--csv", default=f"{d}/clips.csv"); ap.add_argument("--clip_dir", default=f"{d}/clips")
    ap.add_argument("--out", default=f"{d}/joints"); ap.add_argument("--model", default="yolo11x-pose.pt")
    ap.add_argument("--limit", type=int, default=0, help="0 = all clips")
    ap.add_argument("--split", default="", help="only this split (e.g. test)")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    c = pd.read_csv(args.csv, keep_default_na=False)
    if args.split: c = c[c["split"] == args.split]
    names = c["name"].tolist()
    if args.limit: names = names[:args.limit]
    model, done, miss = YOLO(args.model), 0, 0
    for n in names:
        out = os.path.join(args.out, f"{n}.npz"); path = os.path.join(args.clip_dir, f"{n}.mp4")
        if os.path.exists(out): continue
        if not os.path.exists(path): miss += 1; continue
        frames, fps = read_video(path)
        if len(frames) < 5: print("too short", n); continue
        kpts, box = track(model, frames)
        h, w = frames[0].shape[:2]
        np.savez_compressed(out + ".tmp.npz", kpts=kpts, box=box, fps=fps, width=w, height=h)
        os.replace(out + ".tmp.npz", out); done += 1
        if done % 50 == 0:
            print(f"{done} done, last {n}: {len(frames)} frames, {np.isnan(kpts[:, 0, 0]).mean():.0%} without a person", flush=True)
    print(f"finished: {done} new, {miss} clips missing, {len(os.listdir(args.out))} files in {args.out}")


if __name__ == "__main__":
    main()
