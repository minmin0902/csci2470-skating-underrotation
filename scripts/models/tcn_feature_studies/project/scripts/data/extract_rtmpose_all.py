"""RTMPose-x on EVERY frame of every clip (not only the frames YOLO missed).

Why: joints_25fps_fixed.npz mixes two models inside one clip (YOLO where YOLO found the skater,
RTMPose/ViTPose where it didn't). Here one model (RTMPose-x, the same one Judy's pose recovery uses)
does every frame, so each clip is consistent, and it may also fix YOLO's wrong points (left/right swaps, ...).

Where is the skater: our YOLO box, else the box Judy's recovery found, else (only short gaps, <= 5 frames)
a box interpolated between the two known boxes around the gap. We never search for a person again,
so there is no risk of jumping to someone in the audience.

  sbatch slurm/rtmpose_all.sh                         # all clips, 15 GPU jobs at once (Judy's .venv)
  python scripts/data/pack_joints.py --joints ~/skate/data/joints_rtm --name joints_25fps_rtm.npz   # -> dataset/ours/ablation/

Output per clip (~/skate/data/joints_rtm/<name>.npz):
  kpts    (T, 17, 3)  x, y (pixels), RTMPose score; NaN where we had no box
  box     (T, 4)      box we used, x1 y1 x2 y2
  box_src (T,)        0 none, 1 YOLO, 2 Judy's recovery, 3 interpolated
"""
import argparse, csv, os, sys, time
import numpy as np

H = os.path.expanduser("~")


def fill_short_gaps(box, src, max_gap=5):
    """Linear interpolation of the box over NaN runs of <= max_gap frames that have a known box on both sides."""
    box, src = box.copy(), src.copy()
    ok = ~np.isnan(box[:, 0]); t = 0; T = len(box)
    while t < T:
        if ok[t]: t += 1; continue
        e = t
        while e < T and not ok[e]: e += 1
        if t > 0 and e < T and e - t <= max_gap:
            for i in range(t, e):
                w = (i - (t - 1)) / (e - (t - 1))
                box[i] = (1 - w) * box[t - 1] + w * box[e]; src[i] = 3
        t = e
    return box, src


def pick_boxes(name, T, yolo_dir, judy_dir):
    box = np.full((T, 4), np.nan, np.float32); src = np.zeros(T, np.uint8)
    p = os.path.join(yolo_dir, f"{name}.npz")
    if os.path.exists(p):
        b = np.load(p)["box"][:T]; ok = ~np.isnan(b[:, 0]); box[:len(b)][ok] = b[ok]; src[:len(b)][ok] = 1
    p = os.path.join(judy_dir, f"{name}.npz")
    if os.path.exists(p):
        b = np.load(p)["boxes"][:T].astype(np.float32); ok = np.isnan(box[:len(b), 0]) & ~np.isnan(b[:, 0])
        box[:len(b)][ok] = b[ok]; src[:len(b)][ok] = 2
    return fill_short_gaps(box, src)


def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path); frames = []
    fps, w, h = cap.get(5), int(cap.get(3)), int(cap.get(4))
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)                                   # BGR, like rtmlib expects
    cap.release()
    return frames, fps, w, h


def run_clip(frames, box, pose):
    T = min(len(frames), len(box)); k = np.full((len(box), 17, 3), np.nan, np.float32)
    for t in range(T):
        if np.isnan(box[t, 0]): continue
        p, s = pose(frames[t], bboxes=[box[t].tolist()])
        k[t, :, :2], k[t, :, 2] = p[0], s[0]
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{H}/skate/data/clips.csv")
    ap.add_argument("--clips", default=f"{H}/skate/data/clips")
    ap.add_argument("--yolo", default=f"{H}/skate/data/joints")
    ap.add_argument("--judy", default=f"{H}/skating_project/skating_pose_batch/results/clips")
    ap.add_argument("--model", default=f"{H}/skating_project/skating_pose_batch/models/rtmpose-x.onnx")
    ap.add_argument("--out", default=f"{H}/skate/data/joints_rtm")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    names = [r["name"] for r in csv.DictReader(open(a.csv))]
    if a.limit: names = names[:a.limit]
    names = names[a.shard::a.nshards]
    os.makedirs(a.out, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(a.out, f"{n}.npz"))]
    print(f"shard {a.shard}/{a.nshards}: {len(names)} clips, {len(todo)} to do", flush=True)
    if not todo: return

    try: import torch                                       # loads the CUDA/cuDNN libs onnxruntime needs
    except ImportError: pass
    from rtmlib import RTMPose
    pose = RTMPose(a.model, model_input_size=(288, 384), device=a.device)
    prov = pose.session.get_providers()
    if a.device == "cuda" and "CUDAExecutionProvider" not in prov:
        sys.exit(f"RTMPose is not on the GPU ({prov}); fix CUDA first, a CPU run would take days")
    print("providers:", prov, flush=True)

    t0 = time.time(); stats = np.zeros(4, int)
    for i, n in enumerate(todo):
        v = os.path.join(a.clips, f"{n}.mp4")
        if not os.path.exists(v): print("  no video:", n, flush=True); continue
        frames, fps, w, h = read_frames(v)
        box, src = pick_boxes(n, len(frames), a.yolo, a.judy)
        k = run_clip(frames, box, pose)
        stats += np.bincount(src, minlength=4)
        tmp = os.path.join(a.out, f"{n}.tmp.npz")
        np.savez_compressed(tmp, kpts=k, box=box, box_src=src, fps=fps, width=w, height=h)
        os.replace(tmp, os.path.join(a.out, f"{n}.npz"))
        if i % 20 == 0 or i == len(todo) - 1:
            print(f"  {i + 1}/{len(todo)} {n}  {time.time() - t0:.0f}s", flush=True)
    print(f"frames by box source: none {stats[0]}, YOLO {stats[1]}, recovery {stats[2]}, interpolated {stats[3]}")


if __name__ == "__main__":
    main()
