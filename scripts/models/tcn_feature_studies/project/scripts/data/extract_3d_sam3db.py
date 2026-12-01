"""3D body from the video itself with SAM 3D Body (Meta, CVPR 2026), for the clips we already have 2D joints for.

Same idea as extract_3d_hmr.py (4DHumans), but a newer, stronger model:
FineFS 3D joints look like 2D->3D "lifting", which can't tell front from back. SAM 3D Body looks at the
image crop, so it might see front vs back better.

We pass our own skater box from the 2D extraction (joints/<name>.npz), so no person detector is needed.
It imports notebook.utils from the sam-3d-body repo (set SAM3D_REPO if it isn't at ~/sam-3d-body):

  cd ~/sam-3d-body && python ~/csci2470-skating-underrotation/scripts/data/extract_3d_sam3db.py --limit 200
  sbatch slurm/sam3d_all.sh          # all clips, split into 15 jobs (--shard i --nshards 15)

Each file  joints3d_sam3db/<name>.npz :
  kp3d    (T, K, 3)  3D keypoints in camera space; NaN where no box
  kp3d is MHR70 order: 0 nose, 1-4 eyes/ears, 5/6 L/R shoulder, 7/8 L/R elbow, 9/10 L/R hip,
                      11/12 L/R knee, 13/14 L/R ankle, 15-20 feet, 21-41 right hand (41 wrist), 42-62 left hand (62 wrist)
  global_rot (T, D)  body rotation the model gives, flattened as it comes (pilot files from before this change don't have it)
  cam_t   (T, 3)
  yaw     (T,)       facing angle around the vertical axis from the hip line, unwrapped (degrees)
At the end it prints the same quick check as pilot A (turned / planned for clean jumps).
Note: pred_global_rots[0] does NOT change over time (we tried, the yaw was 0 everywhere), so we use the hips.
"""
import argparse, contextlib, inspect, io, os, sys
import cv2, numpy as np, pandas as pd


def read_video(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr


def fill_boxes(box):
    box = box.copy(); t = np.arange(len(box)); ok = ~np.isnan(box[:, 0])
    if ok.sum() < 2: return None, ok
    for c in range(4): box[:, c] = np.interp(t, t[ok], box[ok, c])
    return box, ok


L_HIP, R_HIP = 9, 10


def yaw_deg(kp3d):
    """Facing angle around the camera's vertical (y) axis, from the left-right hip line. NaN frames stay NaN."""
    yaw = np.full(len(kp3d), np.nan, np.float32)
    v = kp3d[:, L_HIP] - kp3d[:, R_HIP]; ok = ~np.isnan(v[:, 0])
    if ok.sum() < 2: return yaw
    yaw[ok] = np.degrees(np.unwrap(np.arctan2(v[ok, 2], v[ok, 0])))
    return yaw


def max_turn(yaw, fps=25.0, win=0.8):
    w = max(2, int(round(win * fps))); y = yaw[~np.isnan(yaw)]
    if len(y) <= w: return np.nan
    return float(np.max(np.abs(y[w:] - y[:-w])))


def load_estimator(repo_id):
    # notebook/ and sam_3d_body/ live in the sam-3d-body repo; running a script only puts the script's own
    # folder on the import path, so add the repo (SAM3D_REPO, default ~/sam-3d-body) explicitly
    repo = os.path.expanduser(os.environ.get("SAM3D_REPO", "~/sam-3d-body"))
    if repo not in sys.path: sys.path.insert(0, repo)
    from notebook.utils import setup_sam_3d_body
    # we give our own boxes, so turn off the detector / segmentor / FOV model if the function allows it
    params = inspect.signature(setup_sam_3d_body).parameters
    kw = {k: None for k in ("detector_name", "segmentor_name", "fov_name") if k in params}
    try:
        return setup_sam_3d_body(hf_repo_id=repo_id, **kw)
    except Exception as e:
        print("setup with extras off failed, using defaults:", e)
        return setup_sam_3d_body(hf_repo_id=repo_id)


def predict(est, rgb, box):
    """One frame, one box (x1, y1, x2, y2). Works whether the argument is called bboxes or xyxy."""
    params = inspect.signature(est.process_one_image).parameters
    key = "bboxes" if "bboxes" in params else "xyxy"
    kw = {key: box[None].astype(np.float32)}
    if "inference_type" in params: kw["inference_type"] = "body"          # skip the hand decoder (faster)
    with contextlib.redirect_stdout(io.StringIO()):                      # hide "make sure the input is RGB" every frame
        out = est.process_one_image(rgb, **kw)
    return out[0] if len(out) else None


def get(o, k):
    return o[k] if isinstance(o, dict) else getattr(o, k, None)


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{d}/clips.csv"); ap.add_argument("--clip_dir", default=f"{d}/clips")
    ap.add_argument("--joints2d", default=f"{d}/joints"); ap.add_argument("--out", default=f"{d}/joints3d_sam3db")
    ap.add_argument("--repo_id", default="facebook/sam-3d-body-dinov3")
    ap.add_argument("--limit", type=int, default=0, help="0 = all clips (pilot used the first 200)")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1,
                    help="split the clips into nshards parts and do part number shard (for a Slurm job array)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    est = load_estimator(a.repo_id)
    c = pd.read_csv(a.csv, keep_default_na=False)
    if a.limit: c = c.head(a.limit)
    c = c.iloc[a.shard::a.nshards]
    print(f"shard {a.shard}/{a.nshards}: {len(c)} clips", flush=True)
    rows, printed = [], False
    for _, r in c.iterrows():
        n = r["name"]; out = os.path.join(a.out, f"{n}.npz")
        j2 = os.path.join(a.joints2d, f"{n}.npz"); vid = os.path.join(a.clip_dir, f"{n}.mp4")
        if not os.path.exists(out):
            if not (os.path.exists(j2) and os.path.exists(vid)): continue
            box, ok = fill_boxes(np.load(j2)["box"]); frames = read_video(vid)
            if box is None or not frames: print("no skater box:", n); continue
            T = min(len(frames), len(box)); kp3d, grot, cam_t = None, None, np.full((T, 3), np.nan, np.float32)
            for t in range(T):
                if not ok[t]: continue
                o = predict(est, cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB), box[t])
                if o is None: continue
                if not printed:
                    print("output keys:", list(o.keys()) if isinstance(o, dict) else [k for k in dir(o) if not k.startswith("_")]); printed = True
                k3 = np.asarray(get(o, "pred_keypoints_3d"), np.float32)
                if kp3d is None: kp3d = np.full((T,) + k3.shape, np.nan, np.float32)
                kp3d[t] = k3
                g = get(o, "global_rot")
                if g is not None:                                              # saved as given (flattened), shape checked later
                    g = np.asarray(g, np.float32).reshape(-1)
                    if grot is None: grot = np.full((T, g.size), np.nan, np.float32)
                    if g.size == grot.shape[1]: grot[t] = g
                ct = get(o, "pred_cam_t")
                if ct is not None: cam_t[t] = np.asarray(ct, np.float32).reshape(3)
            if kp3d is None: print("model found nobody:", n); continue
            np.savez_compressed(out + ".tmp.npz", kp3d=kp3d, global_rot=grot if grot is not None else np.zeros((T, 0), np.float32), cam_t=cam_t, yaw=yaw_deg(kp3d))
            os.replace(out + ".tmp.npz", out)
        y = yaw_deg(np.load(out)["kp3d"])                               # from the hips (old pilot files too)
        rows.append((n, r["jump"], float(r["rotations"]), r["label"], max_turn(y)))
        if len(rows) % 25 == 0: print(f"{len(rows)} clips", flush=True)

    df = pd.DataFrame(rows, columns=["name", "jump", "rotations", "label", "max_turn_deg"])
    df.to_csv(os.path.join(a.out, f"turn_check_{a.shard}.csv" if a.nshards > 1 else "turn_check.csv"), index=False)
    ok = df[df.label == "ok"].dropna()
    ok = ok.assign(ratio=ok.max_turn_deg / (ok.rotations * 360))
    print("\nclean jumps: turned / planned (1.0 = perfect)")
    print(ok.groupby("rotations")["ratio"].describe()[["count", "50%", "mean"]].round(2))


if __name__ == "__main__":
    main()
