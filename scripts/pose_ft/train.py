"""Fine-tune the COCO RTMPose-x model and evaluate joint positions on held-out programs."""

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "dataset" / "ours" / "pose_ft80"
W_IN, H_IN, SPLIT = 288, 384, 2.0  # rtmpose-x 384x288, simcc split ratio 2
SIGMA = (6.0, 6.93)  # rtmpose 384x288 config (x, y)
BETA = 10.0
FLIP = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


# ---------------------------------------------------------------- data
def load_inputs():
    """Read only the reviewed coordinates. Split IDs refer to the original frame order within each clip."""
    reviews = defaultdict(dict)
    partial = defaultdict(int)
    with (DATA / "labels.jsonl").open() as fp:
        for line in fp:
            row = json.loads(line)
            clip, t = row["clip"], row["frame"] - 1
            xy = np.array([p if p is not None else [np.nan, np.nan] for p in row["points"]], np.float32)
            if xy.shape != (17, 2) or not np.isfinite(xy).all(axis=1).any() or np.isinf(xy).any():
                raise ValueError(f"Invalid points for {clip} frame {t + 1}")
            if t < 0 or t in reviews[clip]:
                raise ValueError(f"Invalid or duplicate frame {clip}:{t + 1}")
            reviews[clip][t] = xy
            partial[clip] += int(not row["confirmed"])
    split = {"train": [], "validation": [], "test": []}
    seen = set()
    with (DATA / "pose_split.csv").open() as fp:
        for row in csv.DictReader(fp):
            clip = row["clip"]
            frames = reviews[clip]
            points = sum(int(np.isfinite(p).all(axis=1).sum()) for p in frames.values())
            expected = tuple(int(row[k]) for k in ("frames", "labeled_joints", "partially_reviewed_frames"))
            if clip in seen or (len(frames), points, partial[clip]) != expected:
                raise ValueError(f"Pose split or label count mismatch for {clip}")
            split[row["split"]].append(clip)
            seen.add(clip)
    if seen != set(reviews) or [len(v) for v in split.values()] != [80, 6, 8]:
        raise ValueError("Expected 80 training, six validation and eight test clips")
    return reviews, split


def read_frames(path, keep):
    import cv2

    cap = cv2.VideoCapture(path)
    got, t = {}, 0
    last = max(keep)
    while t <= last:
        ok, f = cap.read()
        if not ok:
            break
        if t in keep:
            got[t] = f
        t += 1
    cap.release()
    return got


def build_items(reviews, clips_dir, rtm_dir, train=False):
    """One item per reviewed frame, including sparse labels on partially checked frames."""
    items = []
    for clip, frames in sorted(reviews.items()):
        imgs = read_frames(os.path.join(clips_dir, f"{clip}.mp4"), set(frames))
        with np.load(os.path.join(rtm_dir, f"{clip}.npz")) as raw:
            z = {name: raw[name] for name in ("box", "kpts")}
        for t, xy in sorted(frames.items()):
            if t not in imgs:
                raise ValueError(f"Missing frame {clip}:{t + 1}")
            box = z["box"][t].astype(np.float32) if t < len(z["box"]) else np.full(4, np.nan, np.float32)
            from_hand = bool(np.isnan(box).any())
            if from_hand:
                v = xy[np.isfinite(xy[:, 0])]
                if len(v) < 2 and train:
                    valid = np.flatnonzero(np.isfinite(z["box"]).all(axis=1))
                    if len(valid):
                        box = z["box"][valid[np.argmin(abs(valid - t))]].astype(np.float32)
                    else:
                        box = np.r_[v[0] - [144, 192], v[0] + [144, 192]].astype(np.float32)
                elif len(v) >= 2:
                    box = np.r_[v.min(0), v.max(0)].astype(np.float32)
                else:
                    continue
            if train:
                # Retain usable supervision even when tracking missed the skater.
                v = xy[np.isfinite(xy[:, 0])]
                wh = box[2:] - box[:2]
                if min(wh) <= 1 or (len(v) <= 3 and not ((v >= box[:2]) & (v <= box[2:])).all(1).any()):
                    center = (v.max(0) + v.min(0)) / 2
                    wh = np.maximum(v.max(0) - v.min(0), np.maximum(wh, [96, 128]))
                    box = np.r_[center - wh / 2, center + wh / 2].astype(np.float32)
            base = (
                z["kpts"][t, :, :2].astype(np.float32)
                if t < len(z["kpts"])
                else np.full((17, 2), np.nan, np.float32)
            )
            items.append(dict(clip=clip, t=t, img=imgs[t], box=box, xy=xy, base=base, from_hand=from_hand))
    return items


# ---------------------------------------------------------------- crop (same maths as rtmlib RTMPose.preprocess)
def crop(img, box, jitter=None):
    import cv2
    from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, get_warp_matrix

    center, scale = bbox_xyxy2cs(np.asarray(box, np.float64), padding=1.25)
    rot, flip = 0.0, False
    if jitter is not None:  # training augmentation
        r = jitter
        center = center + r.uniform(-0.08, 0.08, 2) * scale
        scale = scale * r.uniform(0.85, 1.2)
        rot = r.uniform(-20, 20) if r.random() < 0.5 else 0.0
        flip = r.random() < 0.5
    bw, bh = scale
    scale = np.array([bw, bw / (W_IN / H_IN)] if bw > bh * W_IN / H_IN else [bh * W_IN / H_IN, bh])
    M = get_warp_matrix(center, scale, rot, output_size=(W_IN, H_IN))
    x = cv2.warpAffine(img, M, (W_IN, H_IN), flags=cv2.INTER_LINEAR)
    if flip:
        x = x[:, ::-1]
    x = ((x.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
    return np.ascontiguousarray(x), center, scale, M, flip


def to_crop(xy, M, flip):
    c = xy @ M[:, :2].T + M[:, 2]
    if flip:
        c[:, 0] = W_IN - 1 - c[:, 0]
        c = c.copy()
        for a, b in FLIP:
            c[[a, b]] = c[[b, a]]
    return c


def decode(sx, sy, center, scale):
    """Same as rtmlib RTMPose.postprocess (argmax of each SimCC vector)."""
    loc = np.stack([sx.argmax(-1), sy.argmax(-1)], -1).astype(np.float32) / SPLIT
    return loc / np.array([W_IN, H_IN]) * scale + center - scale / 2


# ---------------------------------------------------------------- model
def load_torch_model(onnx_path):
    import onnx
    import torch
    from onnx import numpy_helper
    from onnx2torch import convert

    g = onnx.load(onnx_path)
    # onnx2torch cannot convert a Clip whose min or max input is left empty (""): give it a constant
    k = 0
    for node in g.graph.node:
        if node.op_type != "Clip":
            continue
        for i, v in ((1, -3.4e38), (2, 3.4e38)):
            if len(node.input) > i and node.input[i] == "":
                name = f"clip_fill_{k}"
                k += 1
                g.graph.initializer.append(numpy_helper.from_array(np.array(v, np.float32), name))
                node.input[i] = name
    m = convert(g)
    # onnx2torch keeps MatMul weights and other constants as buffers; float ones (not scalars) become trainable
    init = m.initializers
    n = 0
    for name, b in list(init._buffers.items()):
        if b is not None and b.is_floating_point() and b.numel() > 1:
            del init._buffers[name]
            init.register_parameter(name, torch.nn.Parameter(b.clone()))
            n += 1
    return m, n


def forward(model, x):
    out = model(x)
    if isinstance(out, (list, tuple)):
        return out[0], out[1]
    return out["simcc_x"], out["simcc_y"]


def simcc_loss(sx, sy, tgt, w):
    """mmpose KLDiscretLoss(beta=10, label_softmax=True, use_target_weight=True) on the x and y vectors."""
    import torch
    import torch.nn.functional as F

    loss = 0
    for pred, mu, sig in ((sx, tgt[..., 0], SIGMA[0]), (sy, tgt[..., 1], SIGMA[1])):
        bins = torch.arange(pred.shape[-1], device=pred.device, dtype=pred.dtype)
        lab = torch.exp(-((bins - mu[..., None] * SPLIT) ** 2) / (2 * sig**2))
        lab = F.softmax(lab * BETA, -1)
        kl = F.kl_div(F.log_softmax(pred * BETA, -1), lab, reduction="none").mean(-1)
        loss = loss + (kl * w).sum() / w.sum().clamp(min=1)
    return loss


# ---------------------------------------------------------------- evaluation
def metrics(pred, items):
    """Pixel error and PCK on hand-visible points; PCK threshold = fraction of the person box's long side."""
    err, rel = [], []
    for p, it in zip(pred, items):
        v = ~np.isnan(it["xy"][:, 0]) & ~np.isnan(p[:, 0])
        if not v.any():
            continue
        e = np.linalg.norm(p[v] - it["xy"][v], axis=1)
        size = max(it["box"][2] - it["box"][0], it["box"][3] - it["box"][1], 1.0)
        err.append(e)
        rel.append(e / size)
    e, r = np.concatenate(err), np.concatenate(rel)
    return dict(
        px=float(e.mean()),
        med=float(np.median(e)),
        pck05=float((r < 0.05).mean()),
        pck10=float((r < 0.10).mean()),
        n=int(len(e)),
    )


def predict(model, items, device, bs=32):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            cs = [crop(it["img"], it["box"]) for it in chunk]
            x = torch.from_numpy(np.stack([c[0] for c in cs])).to(device)
            try:
                sx, sy = forward(model, x)
            except Exception:  # model exported with batch 1
                outs = [forward(model, x[k : k + 1]) for k in range(len(x))]
                sx, sy = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
            sx, sy = sx.float().cpu().numpy(), sy.float().cpu().numpy()
            out += [decode(sx[k], sy[k], c[1], c[2]) for k, c in enumerate(cs)]
    return out


def fmt(m):
    return f"px {m['px']:6.2f}  median {m['med']:5.2f}  PCK@0.05 {m['pck05']:.3f}  PCK@0.1 {m['pck10']:.3f}  ({m['n']} points)"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True, help="Directory of jump MP4s")
    ap.add_argument("--rtm", type=Path, required=True, help="Per-clip NPZs with box and kpts")
    ap.add_argument("--model", type=Path, required=True, help="Pretrained RTMPose-x ONNX")
    ap.add_argument("--out", type=Path, required=True, help="New directory for weights and metrics")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="only compare the converted model with onnxruntime")

    a = ap.parse_args()

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if dev != "cuda" and not a.check:
        raise RuntimeError("GPU required")
    reviews, split = load_inputs()
    fit_clips, va_clips, te_clips = [split[g] for g in ("train", "validation", "test")]
    print("clips:", len(fit_clips), len(va_clips), len(te_clips), flush=True)

    model, npromoted = load_torch_model(a.model)
    model = model.to(dev)
    print(
        f"converted {a.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M trainable values "
        f"({npromoted} constant tensors made trainable)",
        flush=True,
    )

    if a.check:  # converted model == onnxruntime?
        import onnxruntime as ort

        sess = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
        x = np.random.RandomState(0).randn(1, 3, H_IN, W_IN).astype(np.float32)
        ref = sess.run(None, {sess.get_inputs()[0].name: x})
        with torch.no_grad():
            sx, sy = forward(model.cpu().eval(), torch.from_numpy(x))
        print(
            "max |torch - onnxruntime|: simcc_x %.2e, simcc_y %.2e"
            % (np.abs(sx.numpy() - ref[0]).max(), np.abs(sy.numpy() - ref[1]).max())
        )
        try:
            with torch.no_grad():
                forward(model, torch.from_numpy(np.repeat(x, 2, 0)))
            print("batch of 2: ok")
        except Exception as e:
            print("batch of 2 fails (will run one crop at a time):", str(e)[:200])
        return

    t0 = time.time()
    tr = build_items({c: reviews[c] for c in fit_clips}, a.clips, a.rtm, train=True)
    va = build_items({c: reviews[c] for c in va_clips}, a.clips, a.rtm)
    te = build_items({c: reviews[c] for c in te_clips}, a.clips, a.rtm)
    print(
        f"frames: train {len(tr)}, val {len(va)}, test {len(te)} | boxes from hand points: "
        f"{sum(i['from_hand'] for i in tr + va + te)} | {time.time() - t0:.0f}s",
        flush=True,
    )

    for group, items in zip(("train", "validation", "test"), (tr, va, te)):
        if len(items) != sum(len(reviews[c]) for c in split[group]):
            raise ValueError(f"Missing video frames or boxes in {group}")
    print("Usable evaluation frames:", len(va), len(te), flush=True)
    out_dir = a.out
    out_dir.mkdir(parents=True, exist_ok=False)
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    base_te = metrics([i["base"] for i in te], te)
    m0_te = metrics(predict(model, te, dev), te)
    say(f"RTMPose-x, before fine-tuning, test : {fmt(m0_te)}")
    say(f"  (stored joints_rtm points, frames that had a box: {fmt(base_te)} -- should be close)")
    if va:
        m0_va = metrics(predict(model, va, dev), va)
        say(f"before fine-tuning, val : {fmt(m0_va)}")

    opt = torch.optim.AdamW([p for p in model.parameters()], lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    rng_np = np.random.RandomState(a.seed)
    best, best_ep = (m0_va["px"] if va else None), 0
    torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
    log = open(os.path.join(out_dir, "log.csv"), "w")
    log.write("epoch,loss,val_px,val_pck05\n")
    batch1 = False
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng_np.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(order), a.bs):
            xs, tg, ws = [], [], []
            for k in order[i : i + a.bs]:
                it = tr[k]
                x, c, s, M, fl = crop(it["img"], it["box"], jitter=rng_np)
                p = to_crop(it["xy"], M, fl)
                w = ~np.isnan(p[:, 0]) & (p[:, 0] >= 0) & (p[:, 0] < W_IN) & (p[:, 1] >= 0) & (p[:, 1] < H_IN)
                xs.append(x)
                tg.append(np.nan_to_num(p))
                ws.append(w.astype(np.float32))
            x = torch.from_numpy(np.stack(xs)).to(dev)
            tg = torch.from_numpy(np.stack(tg)).to(dev)
            ws = torch.from_numpy(np.stack(ws)).to(dev)
            if not batch1:
                try:
                    sx, sy = forward(model, x)
                except Exception:
                    batch1 = True
                    print("  model takes one crop at a time", flush=True)
            if batch1:
                outs = [forward(model, x[k : k + 1]) for k in range(len(x))]
                sx, sy = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
            loss = simcc_loss(sx, sy, tg, ws)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(xs)
        mv = metrics(predict(model, va, dev), va) if va else None
        log.write(f"{ep},{tot / len(tr):.5f},{mv['px'] if mv else ''},{mv['pck05'] if mv else ''}\n")
        log.flush()
        print(
            f"  epoch {ep:2d} loss {tot / len(tr):.4f}"
            + (f" | val px {mv['px']:.2f} PCK@0.05 {mv['pck05']:.3f}" if mv else "")
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )
        if (mv and mv["px"] < best) or (not va and ep == a.epochs):
            best, best_ep = (mv["px"] if mv else None), ep
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt")))
    say(
        f"\nlr {a.lr}, {a.epochs} epochs, chosen epoch {best_ep}"
        + (" (best val pixel error)" if va else " (last)")
    )
    if va:
        say(f"fine-tuned, val  : {fmt(metrics(predict(model, va, dev), va))}")
    mf = metrics(predict(model, te, dev), te)
    say(f"fine-tuned, test : {fmt(mf)}")
    say(
        f"test change vs RTMPose-x (same frames and boxes): px {mf['px'] - m0_te['px']:+.2f}, "
        f"PCK@0.05 {mf['pck05'] - m0_te['pck05']:+.3f}, PCK@0.1 {mf['pck10'] - m0_te['pck10']:+.3f}"
    )
    say("test clips: " + " ".join(te_clips))
    if va:
        say("val clips: " + " ".join(va_clips))

    try:
        onnx_out = os.path.join(out_dir, "rtmpose-x-ft.onnx")
        model.cpu().eval()
        kw = dict(input_names=["input"], output_names=["simcc_x", "simcc_y"], opset_version=17)
        try:
            torch.onnx.export(model, torch.zeros(1, 3, H_IN, W_IN), onnx_out, dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(model, torch.zeros(1, 3, H_IN, W_IN), onnx_out, **kw)  # older torch
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
        x = np.random.RandomState(1).randn(1, 3, H_IN, W_IN).astype(np.float32)
        r = sess.run(None, {"input": x})
        with torch.no_grad():
            sx, sy = forward(model, torch.from_numpy(x))
        say(
            f"exported {onnx_out} (max diff vs torch {max(np.abs(r[0] - sx.numpy()).max(), np.abs(r[1] - sy.numpy()).max()):.1e})"
        )
    except Exception as e:
        say(f"ONNX export failed ({str(e)[:200]})")
    open(os.path.join(out_dir, "results.txt"), "w").write("\n".join(lines) + "\n")
    print("saved ->", out_dir)
    if any(line.startswith("ONNX export failed") for line in lines):
        raise RuntimeError("ONNX export failed")
    if best_ep == 0:
        print("Validation kept original weights", flush=True)


if __name__ == "__main__":
    main()
