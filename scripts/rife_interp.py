"""AI frame interpolation (RIFE v4.26 heavy via ccvfi): 25 fps clip -> 100 fps (3 new frames per gap).
Only clips whose names are in --names_from (e.g. clips_100_part) so we compare the same clips.
  python rife_interp.py --src clips --names_from clips_100_part --out clips_rife
"""
import argparse, glob, os, time
import cv2, numpy as np, torch
from ccvfi import AutoModel, ConfigType

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="clips"); ap.add_argument("--names_from", default="clips_100_part")
ap.add_argument("--out", default="clips_rife"); ap.add_argument("--factor", type=int, default=4)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device", dev, flush=True)
m = AutoModel.from_pretrained(ConfigType.RIFE_IFNet_v426_heavy, device=dev, fp16=dev.type == "cuda")
names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.names_from, "*.mp4")))


def to_t(img):
    t = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev)
    return t.half() if dev.type == "cuda" else t


for n in names:
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(args.src, n)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    if len(fr) < 2: print("skip", n); continue
    h, w = fr[0].shape[:2]
    vw = cv2.VideoWriter(os.path.join(args.out, n), cv2.VideoWriter_fourcc(*"mp4v"), fps * args.factor, (w, h))
    for a, b in zip(fr, fr[1:]):
        vw.write(a)
        inp = torch.stack([to_t(a), to_t(b)], 0).unsqueeze(0)
        for k in range(1, args.factor):
            o = m.inference(inp, timestep=k / args.factor, scale=1.0)[0]
            img = (o.float().permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1]
            vw.write(np.ascontiguousarray(img))
    vw.write(fr[-1]); vw.release()
    print(f"{n:22s} {len(fr)} -> {(len(fr) - 1) * args.factor + 1} frames  {time.time() - t0:.1f}s", flush=True)
print("done", len(names))
