"""TCN on 2D joints: ok vs under-rotated.

Idea from Bai et al. 2018 (https://github.com/locuslab/TCN): stacked 1D convolutions over time with
growing dilation (1, 2, 4, ...), so the top layer sees the whole jump. We use non-causal convs
(we see the whole clip at once), masked mean+max pooling over time, and one output logit.

  python scripts/models/tcn.py                                  # final 2D joints (joints_25fps_final.npz), 3 seeds
  python scripts/models/tcn.py --joints joints3d_sam3db.npz      # same model on final 3D joints (SAM 3D Body)
  python scripts/models/tcn.py --joints joints3d_finefs.npz      # older files in dataset/ours/ablation/ work by name too
  python scripts/models/tcn.py --epochs 5                        # quick check
  # fair comparison: every model trained and tested on the clips that exist in all the files listed
  python scripts/models/tcn.py --joints joints_25fps_rtm.npz --same_clips_as joints_25fps_rtm.npz joints_25fps_final.npz
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn

from common import load_dataset, make_arrays, val_split, best_threshold, scores, baselines, FORMATS, guess_format


class Block(nn.Module):
    def __init__(self, c_in, c_out, dilation, k=3, drop=0.2):
        super().__init__()
        pad = (k - 1) // 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(drop))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class TCN(nn.Module):
    def __init__(self, c_in=51, hidden=64, levels=6, drop=0.2):
        super().__init__()
        self.blocks = nn.Sequential(*[Block(c_in if i == 0 else hidden, hidden, 2 ** i, drop=drop) for i in range(levels)])
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x, mask):                       # x (B,T,C), mask (B,T)
        h = self.blocks(x.transpose(1, 2))            # (B,H,T)
        m = mask[:, None]
        mean = (h * m).sum(-1) / m.sum(-1).clamp(min=1)
        mx = h.masked_fill(m == 0, -1e9).max(-1).values
        return self.head(torch.cat([mean, mx], 1)).squeeze(1)


FLIP = FORMATS["coco2d"]["flip"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # GPU on Oscar, CPU anywhere else


def augment(x):
    """Mirror the skater (swap left/right joints, flip x). Under-rotation doesn't depend on spin direction."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    if flip.any():
        v = x[flip].view(flip.sum(), x.shape[1], 17, 3)[:, :, FLIP].clone()
        v[..., 0] *= -1
        x = x.clone(); x[flip] = v.view(flip.sum(), x.shape[1], -1)
    return x


@torch.no_grad()
def predict(model, X, M, bs=256):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).to(DEV), torch.from_numpy(M[i:i + bs]).to(DEV))).cpu().numpy()
                           for i in range(0, len(X), bs)])


def run(seed, tr, va, te, a):
    torch.manual_seed(seed); np.random.seed(seed)
    model = TCN(hidden=a.hidden, levels=a.levels, drop=a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    pos_w = torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=DEV)          # ~6: under-rotated jumps are rare
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(DEV) for t in tr)
    best, best_state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            loss = lossf(model(augment(Xtr[idx]), Mtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, *va[:2])
        ap = scores(va[2], pv, 0.5)["pr_auc"]
        if ap > best:
            best, best_state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= a.patience: break
    model.load_state_dict(best_state)
    thr = best_threshold(va[2], predict(model, *va[:2]))
    res = scores(te[2], predict(model, *te[:2]), thr)
    res.update(epochs=ep + 1, val_pr_auc=best)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--joints", default="joints_25fps_final.npz", help="file name in dataset/ours/ or dataset/ours/ablation/")
    ap.add_argument("--fmt", default="", help="coco2d, h36m3d or coco3d (default: guessed from the file name)")
    ap.add_argument("--same_clips_as", nargs="*", default=[], help="only use clips that exist in all these joints files (fair comparison)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    global FLIP
    fmt = a.fmt or guess_format(a.joints); FLIP = FORMATS[fmt]["flip"]
    out_path = a.out or f"results/tcn_{os.path.splitext(a.joints)[0]}.json"

    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in a.same_clips_as:
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    tr, va, te = make_arrays(tr_rows, fmt), make_arrays(va_rows, fmt), make_arrays(test_rows, fmt)
    print(f"joints: {a.joints} ({fmt})")
    print(f"train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} jumps, "
          f"under-rotated: {tr[2].mean():.1%} / {va[2].mean():.1%} / {te[2].mean():.1%}")

    out = {"baselines": baselines(train_rows, test_rows), "tcn": []}
    for s in range(a.seeds):
        t = time.time()
        r = run(s, tr, va, te, a)
        out["tcn"].append(r)
        print(f"seed {s}: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items())
              + f"  ({time.time() - t:.0f}s)")

    print("\ntest set (binary: ok vs under-rotated)")
    print(f"{'':18s}{'PR-AUC':>8s}{'ROC-AUC':>9s}{'prec':>7s}{'recall':>8s}{'F1':>6s}")
    for name, r in out["baselines"].items():
        print(f"{name:18s}{r['pr_auc']:8.3f}{r['roc_auc']:9.3f}{r['precision']:7.2f}{r['recall']:8.2f}{r['f1']:6.2f}")
    k = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    m = {x: np.mean([r[x] for r in out["tcn"]]) for x in k}
    sd = {x: np.std([r[x] for r in out["tcn"]]) for x in k}
    print(f"{'TCN (mean of ' + str(a.seeds) + ')':18s}{m['pr_auc']:8.3f}{m['roc_auc']:9.3f}{m['precision']:7.2f}{m['recall']:8.2f}{m['f1']:6.2f}")
    print(f"{'  ± std':18s}{sd['pr_auc']:8.3f}{sd['roc_auc']:9.3f}{sd['precision']:7.2f}{sd['recall']:8.2f}{sd['f1']:6.2f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
