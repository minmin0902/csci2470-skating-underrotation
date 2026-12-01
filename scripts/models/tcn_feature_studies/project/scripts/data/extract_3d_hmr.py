"""3D body from the video itself (4DHumans / HMR 2.0), for the clips we already have 2D joints for.

Why: FineFS 3D joints look like 2D->3D "lifting", which can't tell front from back, so fast spins
get smoothed out (pilot A). HMR 2.0 looks at the image crop, so it might see front vs back better.

We reuse the skater box from our 2D extraction (joints/<name>.npz), so no extra person detector is needed.

  python scripts/data/extract_3d_hmr.py --limit 200          # pilot: first 200 clips
  python scripts/data/extract_3d_hmr.py                      # all clips

Each file  joints3d_hmr/<name>.npz :
  kp3d         (T, 44, 3)  3D joints from HMR 2.0 (camera space, metres); NaN where no box
  orient       (T, 3, 3)   body rotation relative to the camera (SMPL global_orient) -> which way the body faces
  body_pose    (T, 23, 3, 3), betas (T, 10), cam (T, 3)
  yaw          (T,)        facing angle around the vertical axis, unwrapped (degrees)
At the end it prints a quick check like pilot A: for clean jumps, how many degrees the body turned in the
fastest 0.8 s window vs. the planned rotations.
"""
import argparse, os
import cv2, numpy as np, pandas as pd, torch

from hmr2.models import download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.utils import recursive_to


def read_video(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr


def fill_boxes(box):
    """Interpolate missing boxes over time (short gaps only matter; long gaps stay approximate)."""
    box = box.copy(); t = np.arange(len(box)); ok = ~np.isnan(box[:, 0])
    if ok.sum() < 2: return None, ok
    for c in range(4): box[:, c] = np.interp(t, t[ok], box[ok, c])
    return box, ok


def yaw_deg(orient):
    """Angle of the body's forward direction around the camera's vertical (y) axis, unwrapped.
    Frames without a body stay NaN."""
    yaw = np.full(len(orient), np.nan, np.float32)
    v = ~np.isnan(orient[:, 0, 0])
    if v.sum() < 2: return yaw
    fwd = orient[v][:, :, 2]                    # body z-axis in camera space
    yaw[v] = np.degrees(np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])))
    return yaw


def max_turn(yaw, fps=25.0, win=0.8):
    """Biggest turn (degrees) inside any 0.8 s window, like the air phase in pilot A."""
    w = max(2, int(round(win * fps))); y = yaw[~np.isnan(yaw)]
    if len(y) <= w: return np.nan
    return float(np.max(np.abs(y[w:] - y[:-w])))


@torch.no_grad()
def run_clip(model, cfg, frames, box, device, batch=64):
    T = len(frames)
    out = {"kp3d": np.full((T, 44, 3), np.nan, np.float32), "orient": np.full((T, 3, 3), np.nan, np.float32),
           "body_pose": np.full((T, 23, 3, 3), np.nan, np.float32), "betas": np.full((T, 10), np.nan, np.float32),
           "cam": np.full((T, 3), np.nan, np.float32)}
    ds = torch.utils.data.ConcatDataset([ViTDetDataset(cfg, frames[t], box[t:t + 1]) for t in range(T)])
    t0 = 0
    for b in torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        o = model(recursive_to(b, device)); n = o["pred_cam"].shape[0]; sl = slice(t0, t0 + n)
        out["kp3d"][sl] = o["pred_keypoints_3d"].cpu().numpy()
        out["orient"][sl] = o["pred_smpl_params"]["global_orient"][:, 0].cpu().numpy()
        out["body_pose"][sl] = o["pred_smpl_params"]["body_pose"].cpu().numpy()
        out["betas"][sl] = o["pred_smpl_params"]["betas"].cpu().numpy()
        out["cam"][sl] = o["pred_cam"].cpu().numpy()
        t0 += n
    return out


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{d}/clips.csv"); ap.add_argument("--clip_dir", default=f"{d}/clips")
    ap.add_argument("--joints2d", default=f"{d}/joints"); ap.add_argument("--out", default=f"{d}/joints3d_hmr")
    ap.add_argument("--limit", type=int, default=0, help="0 = all clips (pilot used the first 200)")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    download_models()                                   # checkpoint -> ~/.cache/4DHumans (first time only)
    model, cfg = load_hmr2(DEFAULT_CHECKPOINT); model = model.to(device).eval()

    c = pd.read_csv(a.csv, keep_default_na=False)
    if a.limit: c = c.head(a.limit)
    rows = []
    for _, r in c.iterrows():
        n = r["name"]; out = os.path.join(a.out, f"{n}.npz")
        j2 = os.path.join(a.joints2d, f"{n}.npz"); vid = os.path.join(a.clip_dir, f"{n}.mp4")
        if not os.path.exists(out):
            if not (os.path.exists(j2) and os.path.exists(vid)): continue
            box, ok = fill_boxes(np.load(j2)["box"])
            frames = read_video(vid)
            if box is None or len(frames) == 0: print("no skater box:", n); continue
            T = min(len(frames), len(box)); res = run_clip(model, cfg, frames[:T], box[:T], device, a.batch)
            for k in res: res[k][:T][~ok[:T]] = np.nan          # don't trust frames where 2D found nobody
            res["yaw"] = yaw_deg(res["orient"])
            np.savez_compressed(out + ".tmp.npz", **res); os.replace(out + ".tmp.npz", out)
        y = np.load(out)["yaw"]
        rows.append((n, r["jump"], float(r["rotations"]), r["label"], max_turn(y)))
        if len(rows) % 25 == 0: print(f"{len(rows)} clips", flush=True)

    # quick check like pilot A: clean jumps should turn about rotations * 360 degrees in the air
    df = pd.DataFrame(rows, columns=["name", "jump", "rotations", "label", "max_turn_deg"])
    df.to_csv(os.path.join(a.out, "turn_check.csv"), index=False)
    ok = df[df.label == "ok"].dropna()
    ok = ok.assign(ratio=ok.max_turn_deg / (ok.rotations * 360))
    print("\nclean jumps: turned / planned (1.0 = perfect)")
    print(ok.groupby("rotations")["ratio"].describe()[["count", "50%", "mean"]].round(2))


if __name__ == "__main__":
    main()
