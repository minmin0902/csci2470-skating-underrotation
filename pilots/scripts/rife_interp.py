"""AI frame interpolation (RIFE v4.26 heavy via ccvfi): 25 fps clip -> 100 fps (3 new frames per gap).
Pick clips either from a folder (--names_from) or from clips.csv (--csv, optionally --split test).
--shard k/n runs only every n-th clip (for Slurm array jobs). Finished clips are skipped.
  python rife_interp.py --csv ~/skate/data/clips.csv --split test --src ~/skate/data/clips --out ~/skate/data/clips_rife
"""
import argparse, glob, os, time
import cv2, numpy as np, torch
from ccvfi import AutoModel, ConfigType

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="clips"); ap.add_argument("--names_from", default="clips_100_part")
ap.add_argument("--out", default="clips_rife"); ap.add_argument("--factor", type=int, default=4)
ap.add_argument("--csv", default=""); ap.add_argument("--split", default="")
ap.add_argument("--shard", default="0/1", help="k/n: this task does clips k, k+n, k+2n, ...")
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device", dev, flush=True)
m = AutoModel.from_pretrained(ConfigType.RIFE_IFNet_v426_heavy, device=dev, fp16=dev.type == "cuda")
if args.csv:
    import pandas as pd
    c = pd.read_csv(args.csv, keep_default_na=False)
    if args.split: c = c[c["split"] == args.split]
    names = [f"{n}.mp4" for n in c["name"]]
else:
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.names_from, "*.mp4")))
k, n_sh = map(int, args.shard.split("/")); names = names[k::n_sh]
print(len(names), "clips in this shard", flush=True)


def to_t(img):
    t = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev)
    return t.half() if dev.type == "cuda" else t


for n in names:
    if os.path.exists(os.path.join(args.out, n)): continue
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(args.src, n)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    if len(fr) < 2: print("skip", n); continue
    h, w = fr[0].shape[:2]
    tmp = os.path.join(args.out, n + ".tmp.mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps * args.factor, (w, h))
    for a, b in zip(fr, fr[1:]):
        vw.write(a)
        inp = torch.stack([to_t(a), to_t(b)], 0).unsqueeze(0)
        for k in range(1, args.factor):
            o = m.inference(inp, timestep=k / args.factor, scale=1.0)[0]
            img = (o.float().permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1]
            vw.write(np.ascontiguousarray(img))
    vw.write(fr[-1]); vw.release(); os.replace(tmp, os.path.join(args.out, n))
    print(f"{n:22s} {len(fr)} -> {(len(fr) - 1) * args.factor + 1} frames  {time.time() - t0:.1f}s", flush=True)
print("done", len(names))
