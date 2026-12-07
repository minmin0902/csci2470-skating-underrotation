"""Image features of the landing: run a pretrained image network (ResNet-50, ImageNet) on the skater crops.

Why: the joints do not show the blade on the ice, the picture might. We do not train the image network, we only
use it as a feature extractor (lecture 9, "Can we re-use a trained network?").

Input: the landing crops made by rife_landing.py (~/skate/data/clips_land100/<name>.mp4 + .npz). Only the real
25 fps frames are used (every 4th frame of the 100 fps file), so this does not need the RIFE frames.
For every frame two crops go through the network:
  0 = whole skater (the skater box, made square)
  1 = legs         (a square around the lower 45% of the skater box, so the feet are about 2x bigger)
Output: ~/skate/data/img_land25.npz   feats (clips, 25, 2, 2048) float16 | length (real frames per clip) | start | names

  python scripts/data/extract_img_landing.py          # CPU is fine (about 1-2 h with 16 cores); a GPU takes minutes
"""
import argparse, glob, os, time
import cv2, numpy as np, torch, torchvision

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
N = 25


def square(img, cx, cy, side, size=224):
    """square crop around (cx, cy); outside the picture is filled with the edge colour"""
    h, w = img.shape[:2]; r = max(side / 2, 8)
    x0, y0, x1, y1 = int(round(cx - r)), int(round(cy - r)), int(round(cx + r)), int(round(cy + r))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad: img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE); x0 += pad; x1 += pad; y0 += pad; y1 += pad
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA if x1 - x0 > size else cv2.INTER_CUBIC)


def crops(img, box):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    body = square(img, (x0 + x1) / 2, (y0 + y1) / 2, 1.1 * max(w, h))
    legs = square(img, (x0 + x1) / 2, y1 - 0.225 * h, 1.1 * max(0.45 * h, min(w, 0.6 * h)))
    return body, legs


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{d}/clips_land100"); ap.add_argument("--out", default=f"{d}/img_land25.npz")
    ap.add_argument("--weights", default="IMAGENET1K_V2"); ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--save_examples", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torchvision.models.resnet50(weights=None if a.weights == "none" else a.weights)
    net.fc = torch.nn.Identity(); net.eval().to(dev)
    files = sorted(glob.glob(os.path.join(a.src, "*.npz")))
    files = [f for f in files if os.path.exists(f[:-4] + ".mp4")]
    if a.limit: files = files[:a.limit]
    print(f"{len(files)} clips, device {dev}, {torch.get_num_threads()} threads", flush=True)

    feats = np.zeros((len(files), N, 2, 2048), np.float16); length = np.zeros(len(files), np.int64)
    start = np.zeros(len(files), np.int64); names = []; t0 = time.time()
    for i, f in enumerate(files):
        z = np.load(f); box, factor = z["box"], int(z["factor"]); names.append(os.path.basename(f)[:-4]); start[i] = int(z["start"])
        cap = cv2.VideoCapture(f[:-4] + ".mp4"); batch = []; j = 0
        while True:
            ok, fr = cap.read()
            if not ok: break
            if j % factor == 0 and j < len(box) and len(batch) < 2 * N:
                batch += list(crops(fr, box[j]))
            j += 1
        cap.release()
        if not batch: continue
        if a.save_examples and i < 6:
            os.makedirs(a.save_examples, exist_ok=True); k = min(len(batch) // 2 - 1, 8)       # about 2 frames after the peak
            cv2.imwrite(os.path.join(a.save_examples, names[-1] + ".jpg"), np.hstack([batch[2 * k], batch[2 * k + 1]]))
        x = (np.stack(batch)[:, :, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
        with torch.no_grad():
            out = torch.cat([net(torch.from_numpy(x[s:s + a.bs]).permute(0, 3, 1, 2).contiguous().to(dev)) for s in range(0, len(x), a.bs)])
        n = len(batch) // 2; feats[i, :n] = out.cpu().numpy().reshape(n, 2, 2048); length[i] = n
        if (i + 1) % 100 == 0:
            print(f"{i + 1} clips, {(time.time() - t0) / (i + 1):.2f} s per clip", flush=True)
    np.savez(a.out, feats=feats, length=length, start=start, names=np.array(names))
    print(f"saved {len(names)} clips ({(length > 0).sum()} with frames) -> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
