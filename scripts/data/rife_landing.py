"""More frames around the landing: cut the flight + landing out of every solo jump clip and make it 100 fps with RIFE.

Why: the final model decides from the landing (scripts/models/where_looks.py), and at 25 fps the skater turns up to
~80 degrees between two frames. RIFE (the AI frame interpolation from pilot 4) adds 3 frames in every gap.

For every solo jump we already have 3D joints for:
  1. find the flight (frame where the body turns fastest, same detector as split_combos.py)
  2. keep 6 frames before it to 19 after it (25 frames = 1 second: flight + landing)
  3. crop the video to the skater (the boxes from extract_joints.py + a margin), so RIFE and the files stay small
  4. RIFE x4 -> 97 frames at 100 fps
Output per clip in ~/skate/data/clips_land100/:  <name>.mp4 (the 100 fps crop)  and  <name>.npz
  box (97, 4) skater box on every new frame, in crop pixels | start, peak: frames of the 25 fps clip | crop (x0, y0, x1, y1)

  python scripts/data/rife_landing.py --shard 0/2          # on a GPU, needs ccvfi (see pilots/); finished clips are skipped

The first half of the flight (added later, slurm/flight100_all.sh): --before 14 --after -5 --out ~/skate/data/clips_flight100
gives frames peak-14 ... peak-6 (9 frames -> 33 at 100 fps); its last frame is the first frame of the landing window.
"""
import argparse, os, sys, time
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_dataset
from split_combos import find_jumps

BEFORE, AFTER = 6, 19


def window(peak, T, before=BEFORE, after=AFTER):
    return max(0, peak - before), min(T, peak + after)


def fill_boxes(box):
    box = box.copy(); t = np.arange(len(box)); ok = ~np.isnan(box[:, 0])
    if ok.sum() < 2: return None
    for c in range(4): box[:, c] = np.interp(t, t[ok], box[ok, c])
    return box


def crop_of(box, w, h, margin=0.25):
    """one crop that holds the skater on every frame of the window, with a margin; even width and height"""
    x0, y0, x1, y1 = box[:, 0].min(), box[:, 1].min(), box[:, 2].max(), box[:, 3].max()
    m = margin * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m))
    return x0, y0, x1 - (x1 - x0) % 2, y1 - (y1 - y0) % 2


def box_100(box, crop, factor):
    """skater box on every new frame: straight line between the two real frames, moved into crop pixels"""
    t = np.arange((len(box) - 1) * factor + 1) / factor
    b = np.stack([np.interp(t, np.arange(len(box)), box[:, c]) for c in range(4)], 1)
    b[:, [0, 2]] -= crop[0]; b[:, [1, 3]] -= crop[1]
    return b.astype(np.float32)


def main():
    d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db.npz"); ap.add_argument("--same_clips_as", default="joints_25fps_final.npz")
    ap.add_argument("--clip_dir", default=f"{d}/clips"); ap.add_argument("--boxes", default=f"{d}/joints")
    ap.add_argument("--out", default=f"{d}/clips_land100"); ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--before", type=int, default=BEFORE, help="window starts this many frames before the flight peak")
    ap.add_argument("--after", type=int, default=AFTER, help="window ends this many frames after it (not included); can be negative")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    other = {r["name"] for r in load_dataset(joints=a.same_clips_as)}
    rows = [r for r in load_dataset(joints=a.joints) if r["name"] in other]
    rows.sort(key=lambda r: (r["split"] != "test", r["label"] == "ok"))          # test first, then under-rotated
    if a.limit: rows = rows[:a.limit]
    k, n = map(int, a.shard.split("/")); rows = rows[k::n]
    print(f"shard {a.shard}: {len(rows)} clips", flush=True)

    import torch
    from ccvfi import AutoModel, ConfigType
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(ConfigType.RIFE_IFNet_v426_heavy, device=dev, fp16=dev.type == "cuda")

    def to_t(img):
        t = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev)
        return t.half() if dev.type == "cuda" else t

    done = 0; t0 = time.time()
    for r in rows:
        name = r["name"]; side = os.path.join(a.out, name + ".npz")
        if os.path.exists(side): continue
        vid, bx = os.path.join(a.clip_dir, name + ".mp4"), os.path.join(a.boxes, name + ".npz")
        if not (os.path.exists(vid) and os.path.exists(bx)): print("missing video or boxes:", name); continue
        box = fill_boxes(np.load(bx)["box"])
        cap = cv2.VideoCapture(vid); fr = []
        while True:
            ok, f = cap.read()
            if not ok: break
            fr.append(f)
        if box is None or len(fr) < 2: print("no skater box:", name); continue
        T = min(len(fr), len(box), len(r["kpts"]))
        peak = find_jumps(r["kpts"][:T], 1)[0][0]; s, e = window(peak, T, a.before, a.after)
        if e - s < 4: print("window too short:", name); continue
        h, w = fr[0].shape[:2]; crop = crop_of(box[s:e], w, h)
        fr = [f[crop[1]:crop[3], crop[0]:crop[2]] for f in fr[s:e]]
        tmp = os.path.join(a.out, name + ".tmp.mp4")
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25.0 * a.factor, (crop[2] - crop[0], crop[3] - crop[1]))
        for f0, f1 in zip(fr, fr[1:]):
            vw.write(np.ascontiguousarray(f0))
            inp = torch.stack([to_t(f0), to_t(f1)], 0).unsqueeze(0)
            for j in range(1, a.factor):
                o = model.inference(inp, timestep=j / a.factor, scale=1.0)[0]
                vw.write(np.ascontiguousarray((o.float().permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1]))
        vw.write(np.ascontiguousarray(fr[-1])); vw.release(); os.replace(tmp, os.path.join(a.out, name + ".mp4"))
        np.savez(side, box=box_100(box[s:e], crop, a.factor), start=s, peak=peak, crop=np.array(crop), factor=a.factor)
        done += 1
        if done % 50 == 0: print(f"{done} clips, {(time.time() - t0) / done:.1f} s per clip", flush=True)
    print("done", done)


if __name__ == "__main__":
    main()
