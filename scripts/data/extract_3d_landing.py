"""SAM 3D Body on the 100 fps landing crops from rife_landing.py (same model and settings as extract_3d_sam3db.py).

Two passes, so that a 50 fps version is ready after half of the work:
  --phase 1   every second frame (0, 2, 4, ...): the 25 fps frames and the middle frame of every gap  -> 50 fps
  --phase 2   the frames in between (1, 3, 5, ...)                                                   -> 100 fps
Every frame is done from the same cropped video, also the real 25 fps frames, so all frames are comparable.

Output  ~/skate/data/joints3d_land100/<name>.npz :  kp3d (97, 70, 3) MHR70, NaN where not done yet | done (97,) | start, peak

  sbatch slurm/land100_sam3d.sh        (started by slurm/land100_all.sh)
"""
import argparse, glob, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_3d_sam3db import load_estimator, predict, get, read_video


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{d}/clips_land100"); ap.add_argument("--out", default=f"{d}/joints3d_land100")
    ap.add_argument("--phase", type=int, default=1, choices=[1, 2])
    ap.add_argument("--repo_id", default="facebook/sam-3d-body-dinov3")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.src, "*.npz")))
    if a.limit: names = names[:a.limit]
    names = names[a.shard::a.nshards]
    print(f"phase {a.phase}, shard {a.shard}/{a.nshards}: {len(names)} clips", flush=True)
    est = load_estimator(a.repo_id); n_done = 0
    for name in names:
        side = np.load(os.path.join(a.src, name + ".npz")); box = side["box"]; out = os.path.join(a.out, name + ".npz")
        want = np.arange(len(box)) % 2 == (a.phase - 1)
        if os.path.exists(out):
            z = np.load(out); kp3d, done = z["kp3d"], z["done"]
        else:
            kp3d, done = np.full((len(box), 70, 3), np.nan, np.float32), np.zeros(len(box), bool)
        todo = np.where(want & ~done)[0]
        if len(todo):
            frames = read_video(os.path.join(a.src, name + ".mp4"))
            for t in todo:
                if t >= len(frames): continue
                o = predict(est, cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB), box[t])
                if o is not None:
                    k3 = np.asarray(get(o, "pred_keypoints_3d"), np.float32)
                    if k3.shape == kp3d.shape[1:]: kp3d[t] = k3
                    elif not n_done: print("unexpected keypoint shape:", k3.shape, flush=True)
                done[t] = True
            np.savez_compressed(out + ".tmp.npz", kp3d=kp3d, done=done, start=side["start"], peak=side["peak"])
            os.replace(out + ".tmp.npz", out)
        n_done += 1
        if n_done % 25 == 0: print(f"{n_done} clips", flush=True)
    print("done", n_done)


if __name__ == "__main__":
    main()
