"""3D body from the video itself with SAM 3D Body (Meta, CVPR 2026), for the clips we already have 2D joints for.

Same idea as extract_3d_hmr.py (4DHumans), but a newer, stronger model:
FineFS 3D joints look like 2D->3D "lifting", which can't tell front from back. SAM 3D Body looks at the
image crop, so it might see front vs back better.

We pass our own skater box from the 2D extraction (joints/<name>.npz), so no person detector is needed.
It imports notebook.utils from the sam-3d-body repo (set SAM3D_REPO if it isn't at ~/sam-3d-body):

  cd ~/sam-3d-body && python ~/csci2470-skating-underrotation/scripts/data/extract_3d_sam3db.py --limit 200

Each file  joints3d_sam3db/<name>.npz :
  kp3d    (T, K, 3)  3D keypoints in camera space; NaN where no box
  orient  (T, 3, 3)  root (body) rotation -> which way the body faces
  cam_t   (T, 3)
  yaw     (T,)       facing angle around the vertical axis, unwrapped (degrees)
At the end it prints the same quick check as pilot A (turned / planned for clean jumps).
"""
import argparse, inspect, os, sys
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


def yaw_deg(orient, col):
    """Facing angle around the camera's vertical (y) axis, from one horizontal body axis. NaN frames stay NaN."""
    yaw = np.full(len(orient), np.nan, np.float32)
    v = ~np.isnan(orient[:, 0, 0])
    if v.sum() < 2: return yaw
    a = orient[v][:, :, col]
    yaw[v] = np.degrees(np.unwrap(np.arctan2(a[:, 0], a[:, 2])))
    return yaw


def horizontal_col(orient):
    """Which body axis lies flattest in the camera's x-z plane (so it turns when the skater spins).
    Picked from the data, so we don't depend on the body model's axis convention."""
    v = orient[~np.isnan(orient[:, 0, 0])]
    if len(v) == 0: return 2
    flat = np.linalg.norm(v[:, [0, 2], :], axis=1).mean(0)     # per column: size of its x-z part
    return int(np.argmax(flat))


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
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    est = load_estimator(a.repo_id)
    c = pd.read_csv(a.csv, keep_default_na=False)
    if a.limit: c = c.head(a.limit)
    rows, printed = [], False
    for _, r in c.iterrows():
        n = r["name"]; out = os.path.join(a.out, f"{n}.npz")
        j2 = os.path.join(a.joints2d, f"{n}.npz"); vid = os.path.join(a.clip_dir, f"{n}.mp4")
        if not os.path.exists(out):
            if not (os.path.exists(j2) and os.path.exists(vid)): continue
            box, ok = fill_boxes(np.load(j2)["box"]); frames = read_video(vid)
            if box is None or not frames: print("no skater box:", n); continue
            T = min(len(frames), len(box)); kp3d, orient, cam_t = None, np.full((T, 3, 3), np.nan, np.float32), np.full((T, 3), np.nan, np.float32)
            for t in range(T):
                if not ok[t]: continue
                o = predict(est, cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB), box[t])
                if o is None: continue
                if not printed:
                    print("output keys:", list(o.keys()) if isinstance(o, dict) else [k for k in dir(o) if not k.startswith("_")]); printed = True
                k3 = np.asarray(get(o, "pred_keypoints_3d"), np.float32)
                if kp3d is None: kp3d = np.full((T,) + k3.shape, np.nan, np.float32)
                kp3d[t] = k3
                rots = get(o, "pred_global_rots")
                if rots is not None: orient[t] = np.asarray(rots, np.float32).reshape(-1, 3, 3)[0]   # root joint
                ct = get(o, "pred_cam_t")
                if ct is not None: cam_t[t] = np.asarray(ct, np.float32).reshape(3)
            if kp3d is None: print("model found nobody:", n); continue
            col = horizontal_col(orient)
            np.savez_compressed(out + ".tmp.npz", kp3d=kp3d, orient=orient, cam_t=cam_t, yaw=yaw_deg(orient, col), yaw_axis=col)
            os.replace(out + ".tmp.npz", out)
        y = np.load(out)["yaw"]
        rows.append((n, r["jump"], float(r["rotations"]), r["label"], max_turn(y)))
        if len(rows) % 25 == 0: print(f"{len(rows)} clips", flush=True)

    df = pd.DataFrame(rows, columns=["name", "jump", "rotations", "label", "max_turn_deg"])
    df.to_csv(os.path.join(a.out, "turn_check.csv"), index=False)
    ok = df[df.label == "ok"].dropna()
    ok = ok.assign(ratio=ok.max_turn_deg / (ok.rotations * 360))
    print("\nclean jumps: turned / planned (1.0 = perfect)")
    print(ok.groupby("rotations")["ratio"].describe()[["count", "50%", "mean"]].round(2))


if __name__ == "__main__":
    main()
