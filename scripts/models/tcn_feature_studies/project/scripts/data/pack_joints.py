"""Pack all per-clip joint files into ONE small file for GitHub, so teammates can train without Oscar.

  python scripts/data/pack_joints.py            # -> dataset/ours/ablation/joints_25fps.npz + dataset/ours/clips.csv

Inside joints_25fps.npz:
  kpts    (total_frames, 17, 3) float16   x, y (pixels) and confidence, all clips stacked; NaN = no person
  offsets (n_clips + 1,)        int64     clip i is kpts[offsets[i]:offsets[i+1]]
  names   (n_clips,)            str       same order as dataset/ours/clips.csv
  width, height, fps (n_clips,)
Use load_dataset() below (or scripts/data/dataset.py) instead of reading it by hand.
"""
import argparse, os, shutil
import numpy as np, pandas as pd


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{d}/clips.csv"); ap.add_argument("--joints", default=f"{d}/joints")
    ap.add_argument("--out", default="dataset/ours/ablation", help="where the joints file goes")
    ap.add_argument("--csv_out", default="dataset/ours", help="where clips.csv goes (main 2D run only)")
    ap.add_argument("--name", default="joints_25fps.npz"); ap.add_argument("--split", default="")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    clips = pd.read_csv(args.csv, keep_default_na=False)
    if args.split: clips = clips[clips["split"] == args.split]
    keep, parts, offs, W, H, F = [], [], [0], [], [], []
    for n in clips["name"]:
        p = os.path.join(args.joints, f"{n}.npz")
        if not os.path.exists(p): print("missing", n); continue
        z = np.load(p)
        parts.append(z["kpts"].astype(np.float16)); offs.append(offs[-1] + len(z["kpts"]))
        keep.append(n); W.append(int(z["width"])); H.append(int(z["height"])); F.append(float(z["fps"]))
    clips = clips[clips["name"].isin(keep)]
    out = os.path.join(args.out, args.name)
    np.savez_compressed(out, kpts=np.concatenate(parts), offsets=np.array(offs, np.int64), names=np.array(keep),
                        width=np.array(W), height=np.array(H), fps=np.array(F))
    if not args.split and args.name == "joints_25fps.npz":     # only the main 2D run rewrites clips.csv
        clips.to_csv(os.path.join(args.csv_out, "clips.csv"), index=False)
    print(f"{len(keep)} clips, {offs[-1]} frames -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
