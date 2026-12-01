"""TCN + improvements (local experiments, same data / split / metrics as tcn.py).

Options (all off by default = same as tcn.py):
  --meta      jump type (one-hot) + planned rotations, attached after pooling
  --vel       frame-to-frame velocity of every joint value
  --angles    rotation features. 3D: facing angle of the shoulder line and hip line (sin, cos),
              turn per frame, total turns so far. 2D: signed left-right width of shoulders / hips,
              its change per frame, and how many times it flipped sign (half turns) so far
  --joints2   a second joints file (e.g. 3D) whose channels are added next to the first one (2D + 3D)
Each run also reports the seed ensemble (average of all seeds' predictions).
Pick settings by the val PR-AUC it prints, not the test one.

  python scripts/models/tcn_plus.py --joints joints_25fps_final.npz --meta --vel --angles --seeds 5
  python scripts/models/tcn_plus.py --joints joints_25fps_final.npz --joints2 joints3d_sam3db.npz --meta
  python scripts/models/tcn_plus.py --joints joints3d_sam3db.npz --save_preds results/preds/tcn_3d.csv   # per-clip predictions
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn

import tcn  # Block, predict-style loop, DEV
from common import load_dataset, make_arrays, val_split, best_threshold, scores, baselines, FORMATS, guess_format

PAIRS = {"coco2d": ((5, 6), (11, 12)), "coco3d": ((5, 6), (11, 12)), "h36m3d": ((11, 14), (4, 1))}


class Features(nn.Module):
    """Extra per-frame inputs, computed inside the model so they stay correct after the mirror augmentation."""
    def __init__(self, parts, vel, angles):
        super().__init__()
        self.parts, self.vel, self.angles = parts, vel, angles             # parts: list of formats, e.g. ["coco2d", "coco3d"]
        three = [i for i, f in enumerate(parts) if f != "coco2d"]
        self.ang_part = three[0] if three else 0

    def forward(self, x, mask):                                            # x (B,T,P*51), mask (B,T)
        B, T, _ = x.shape
        m = mask[..., None]
        out = [x]
        if self.vel:
            prev = torch.cat([x[:, :1], x[:, :-1]], 1)
            mprev = torch.cat([mask[:, :1], mask[:, :-1]], 1)[..., None]
            out.append((x - prev) * m * mprev)
        if self.angles:
            p = self.ang_part; fmt = self.parts[p]
            k = x[..., p * 51:(p + 1) * 51].view(B, T, 17, 3)
            mprev = torch.cat([mask[:, :1] * 0, mask[:, :-1]], 1)
            for a, b in PAIRS[fmt]:
                d = k[:, :, a] - k[:, :, b]
                if fmt == "coco2d":
                    w = d[..., 0]
                    dw = torch.cat([w[:, :1] * 0, w[:, 1:] - w[:, :-1]], 1) * mask * mprev
                    flip = torch.cat([w[:, :1] * 0, ((w[:, 1:] * w[:, :-1]) < 0).float()], 1) * mask * mprev
                    feats = [w * mask, dw, torch.cumsum(flip, 1) / 2 / 4 * mask]          # half-turn count, in units of 4 turns
                else:
                    ang = torch.atan2(d[..., 2], d[..., 0])
                    dd = torch.cat([ang[:, :1] * 0, ang[:, 1:] - ang[:, :-1]], 1)
                    dd = torch.atan2(torch.sin(dd), torch.cos(dd)) * mask * mprev      # turn per frame, wrapped
                    turns = torch.cumsum(dd, 1) / (2 * math.pi) / 4 * mask              # turns so far, in units of 4 turns
                    feats = [torch.sin(ang) * mask, torch.cos(ang) * mask, dd, turns, turns.abs()]
                out += [f[..., None] for f in feats]
        return torch.cat(out, -1)


class TCNPlus(nn.Module):
    def __init__(self, parts, vel, angles, n_meta, hidden=64, levels=6, drop=0.2):
        super().__init__()
        self.feat = Features(parts, vel, angles)
        with torch.no_grad():
            c_in = self.feat(torch.zeros(1, 4, 51 * len(parts)), torch.ones(1, 4)).shape[-1]
        self.blocks = nn.Sequential(*[tcn.Block(c_in if i == 0 else hidden, hidden, 2 ** i, drop=drop) for i in range(levels)])
        self.head = nn.Linear(2 * hidden + n_meta, 1)

    def forward(self, x, mask, z):
        h = self.blocks(self.feat(x, mask).transpose(1, 2))
        m = mask[:, None]
        mean = (h * m).sum(-1) / m.sum(-1).clamp(min=1)
        mx = h.masked_fill(m == 0, -1e9).max(-1).values
        return self.head(torch.cat([mean, mx, z], 1)).squeeze(1)


def augment(x, n_parts):
    """Mirror the skater in every joints part (all parts used here are COCO order)."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    if flip.any():
        v = x[flip].view(flip.sum(), x.shape[1], n_parts, 17, 3)[:, :, :, FLIP].clone()
        v[..., 0] *= -1
        x = x.clone(); x[flip] = v.view(flip.sum(), x.shape[1], -1)
    return x


FLIP = FORMATS["coco2d"]["flip"]


def meta_arrays(rows, vocab):
    z = np.zeros((len(rows), len(vocab) + 1), np.float32)
    for i, r in enumerate(rows):
        if r["jump"] in vocab: z[i, vocab[r["jump"]]] = 1
        z[i, -1] = float(r["rotations"]) / 4
    return z


@torch.no_grad()
def predict(model, X, M, Z, bs=256):
    model.eval(); D = tcn.DEV
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).to(D), torch.from_numpy(M[i:i + bs]).to(D),
                                               torch.from_numpy(Z[i:i + bs]).to(D))).cpu().numpy() for i in range(0, len(X), bs)])


def run(seed, tr, va, te, a, parts, n_meta):
    torch.manual_seed(seed); np.random.seed(seed); D = tcn.DEV
    model = TCNPlus(parts, a.vel, a.angles, n_meta, a.hidden, a.levels, a.drop).to(D)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    pos_w = torch.tensor((1 - tr[3].mean()) / tr[3].mean(), device=D)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, Mtr, Ztr, ytr = (torch.from_numpy(t).to(D) for t in tr)
    best, best_state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=D).split(a.bs):
            loss = lossf(model(augment(Xtr[idx], len(parts)), Mtr[idx], Ztr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        ap = scores(va[3], predict(model, *va[:3]), 0.5)["pr_auc"]
        if ap > best:
            best, best_state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= a.patience: break
    model.load_state_dict(best_state)
    pv, pt = predict(model, *va[:3]), predict(model, *te[:3])
    res = scores(te[3], pt, best_threshold(va[3], pv))
    res.update(epochs=ep + 1, val_pr_auc=best)
    return res, pv, pt


def build(rows, files, fmts, vocab):
    """Stack the joints files side by side (same clip, same frames) -> X (N,T,P*51), M, Z, y."""
    Xs = []
    for f, fmt in zip(files, fmts):
        by = {r["name"]: r for r in load_dataset(joints=f, drop_invalid=False)}
        sub = [dict(r, kpts=by[r["name"]]["kpts"]) for r in rows]
        Xs.append(make_arrays(sub, fmt))
    T = Xs[0][1]
    M = np.minimum.reduce([x[1] for x in Xs]) if len(Xs) > 1 else T
    X = np.concatenate([x[0] for x in Xs], -1) * M[..., None]
    return X, M, meta_arrays(rows, vocab), Xs[0][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints_25fps_final.npz")
    ap.add_argument("--joints2", default="", help="second joints file, put next to the first (e.g. joints3d_sam3db.npz)")
    ap.add_argument("--meta", action="store_true"); ap.add_argument("--vel", action="store_true")
    ap.add_argument("--angles", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--levels", type=int, default=6); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--same_clips_as", nargs="*", default=[]); ap.add_argument("--out", default="")
    ap.add_argument("--save_preds", default="", help="CSV with every val/test clip's predicted probability, per seed and seed mean")
    a = ap.parse_args()

    files = [a.joints] + ([a.joints2] if a.joints2 else [])
    fmts = [guess_format(f) for f in files]
    assert len(files) == 1 or "h36m3d" not in fmts, "2D + 3D needs COCO-order files (use joints3d_sam3db.npz)"
    train_rows, test_rows = load_dataset("train", joints=files[0]), load_dataset("test", joints=files[0])
    for f in set(a.same_clips_as) | set(files[1:]):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    vocab = {j: i for i, j in enumerate(sorted({r["jump"] for r in tr_rows}))} if a.meta else {}
    tr, va, te = (build(r, files, fmts, vocab) for r in (tr_rows, va_rows, test_rows))
    n_meta = tr[2].shape[1] if a.meta else 0
    if not a.meta: tr, va, te = ((x, m, z[:, :0], y) for x, m, z, y in (tr, va, te))
    tag = "+".join(files) + "".join(f" {o}" for o in ("meta", "vel", "angles") if getattr(a, o))
    print(f"setting: {tag}  ({', '.join(fmts)})")
    print(f"train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} jumps")

    runs, PV, PT = [], [], []
    for s in range(a.seeds):
        t = time.time(); r, pv, pt = run(s, tr, va, te, a, fmts, n_meta)
        runs.append(r); PV.append(pv); PT.append(pt)
        print(f"seed {s}: test pr_auc {r['pr_auc']:.3f}  roc {r['roc_auc']:.3f}  f1 {r['f1']:.3f}  val pr_auc {r['val_pr_auc']:.3f}  ({time.time() - t:.0f}s)", flush=True)
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)
    ens = scores(te[3], pt, best_threshold(va[3], pv)); ens["val_pr_auc"] = scores(va[3], pv, 0.5)["pr_auc"]

    k = ["pr_auc", "roc_auc", "precision", "recall", "f1", "val_pr_auc"]
    m = {x: np.mean([r[x] for r in runs]) for x in k}; sd = {x: np.std([r[x] for r in runs]) for x in k}
    print(f"\n{'':22s}{'PR-AUC':>8s}{'ROC-AUC':>9s}{'prec':>7s}{'recall':>8s}{'F1':>6s}{'val PR':>8s}")
    print(f"{'mean of ' + str(a.seeds):22s}{m['pr_auc']:8.3f}{m['roc_auc']:9.3f}{m['precision']:7.2f}{m['recall']:8.2f}{m['f1']:6.2f}{m['val_pr_auc']:8.3f}")
    print(f"{'  ± std':22s}{sd['pr_auc']:8.3f}{sd['roc_auc']:9.3f}{sd['precision']:7.2f}{sd['recall']:8.2f}{sd['f1']:6.2f}{sd['val_pr_auc']:8.3f}")
    print(f"{'ensemble of ' + str(a.seeds):22s}{ens['pr_auc']:8.3f}{ens['roc_auc']:9.3f}{ens['precision']:7.2f}{ens['recall']:8.2f}{ens['f1']:6.2f}{ens['val_pr_auc']:8.3f}")
    if a.save_preds:
        import pandas as pd
        rows = []
        for split, rs, P, y in (("val", va_rows, PV, va[3]), ("test", test_rows, PT, te[3])):
            for s, p in list(enumerate(P)) + [("mean", np.mean(P, 0))]:
                rows += [{"name": r["name"], "split": split, "jump": r["jump"], "label": r["label"], "under": int(yy),
                          "seed": s, "prob": float(pp)} for r, yy, pp in zip(rs, y, p)]
        os.makedirs(os.path.dirname(a.save_preds) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(a.save_preds, index=False)
        print(f"saved {len(rows)} predictions -> {a.save_preds}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"setting": tag, "runs": runs, "ensemble": ens, "baselines": baselines(train_rows, test_rows)},
                  open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
