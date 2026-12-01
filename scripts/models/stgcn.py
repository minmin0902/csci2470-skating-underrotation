"""ST-GCN++ on 2D joints: ok vs under-rotated.

ST-GCN++ from PYSKL (Duan et al. 2022, https://github.com/kennymckormick/pyskl), re-written in plain PyTorch.
Every block = graph conv over the 17 joints (each joint is mixed with the joints it is connected to in the
skeleton), then a multi-scale conv over time. 10 blocks (64 -> 128 -> 256 channels), mean pooling, one output logit.
Unlike PYSKL we keep every frame (no resampling to 100 frames) and ignore the padded frames.
Same data, split, input, training loop and metrics as tcn.py.

  python scripts/models/stgcn.py                                  # final 2D joints, 5 seeds
  python scripts/models/stgcn.py --epochs 1 --seeds 1 --base 16   # quick check (CPU is fine)
  python scripts/models/stgcn.py --feats j,b                      # joints + bones as input
  python scripts/models/stgcn.py --joints joints3d_sam3db.npz     # same model on the final 3D joints
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn

from common import load_dataset, make_arrays, val_split, best_threshold, scores, baselines, FORMATS, guess_format

# COCO skeleton (pyskl layout 'coco'): (joint, parent) pairs, pointing towards the nose (0)
EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 5), (12, 6), (9, 7), (7, 5), (10, 8), (8, 6),
         (5, 0), (6, 0), (1, 0), (3, 1), (2, 0), (4, 2)]
PARENT = [0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 0, 0, 11, 12, 13, 14]     # bones (pyskl): bone v = joint v - joint PARENT[v]


def coco_graph(V=17):
    """3 adjacency matrices (V x V): every joint from itself, from its parent, from its children."""
    def adj(edges):
        A = np.zeros((V, V))
        for i, j in edges: A[j, i] = 1
        return A / np.maximum(A.sum(0, keepdims=True), 1)          # average over the neighbours
    return np.stack([np.eye(V), adj(EDGES), adj([(j, i) for i, j in EDGES])]).astype(np.float32)


class GraphConv(nn.Module):
    """Mix every joint with its neighbours in the skeleton, + residual. Never mixes frames."""
    def __init__(self, c_in, c_out, A, adaptive=True):
        super().__init__()
        self.A = nn.Parameter(A.clone(), requires_grad=adaptive)      # the graph is learned, starting from the skeleton
        self.conv = nn.Conv2d(c_in, c_out * len(A), 1)                 # one set of features per adjacency matrix
        self.bn = nn.BatchNorm2d(c_out)
        self.down = nn.Identity() if c_in == c_out else nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out))

    def forward(self, x):                                              # x (N, C, T, V)
        n, _, t, v = x.shape
        y = self.conv(x).view(n, len(self.A), -1, t, v)
        y = torch.einsum("nkctv,kvw->nctw", y, self.A)                 # joint w = weighted sum of its neighbours v
        return torch.relu(self.bn(y) + self.down(x))


class Branch(nn.Module):
    """One branch of the multi-scale time conv: 1x1 conv, 3x1 conv with dilation d, or 3x1 max-pool."""
    def __init__(self, c_in, c, cfg, stride):
        super().__init__()
        self.cfg = cfg
        if cfg == "1x1":
            self.op = nn.Conv2d(c_in, c, 1, stride=(stride, 1))
            return
        self.pre = nn.Sequential(nn.Conv2d(c_in, c, 1), nn.BatchNorm2d(c), nn.ReLU())   # 1x1 bottleneck first
        if cfg == "max":
            self.op = nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0))
        else:
            self.op = nn.Conv2d(c, c, (3, 1), padding=(cfg, 0), stride=(stride, 1), dilation=(cfg, 1))

    def forward(self, x, m):
        if self.cfg == "1x1": return self.op(x)
        return self.op(self.pre(x) * m)                                # padded frames -> 0 before mixing frames


class MultiScaleTCN(nn.Module):
    """Conv over time, 6 branches (dilation 1 / 2 / 3 / 4, max-pool, 1x1) side by side, then a 1x1 conv."""
    def __init__(self, c_in, c_out, stride=1, drop=0.0):
        super().__init__()
        mid = c_out // 6
        widths = [c_out - 5 * mid] + [mid] * 5                         # add up to c_out
        self.branches = nn.ModuleList(Branch(c_in, w, cfg, stride) for w, cfg in zip(widths, [1, 2, 3, 4, "max", "1x1"]))
        self.transform = nn.Sequential(nn.BatchNorm2d(c_out), nn.ReLU(), nn.Conv2d(c_out, c_out, 1))
        self.bn = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        return self.drop(self.bn(self.transform(torch.cat([b(x, m) for b in self.branches], 1))))


class Block(nn.Module):
    """Graph conv (joints) -> multi-scale conv (frames), + residual."""
    def __init__(self, c_in, c_out, A, stride=1, residual=True, adaptive=True, drop=0.0):
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, A, adaptive)
        self.tcn = MultiScaleTCN(c_out, c_out, stride, drop)
        self.stride = stride
        if not residual: self.res = None
        elif c_in == c_out and stride == 1: self.res = nn.Identity()
        else: self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=(stride, 1)), nn.BatchNorm2d(c_out))

    def forward(self, x, m):                                           # m (N, 1, T, 1): 1 = real frame
        y = self.tcn(self.gcn(x), m)
        if self.res is not None: y = y + self.res(x)
        m = m[:, :, ::self.stride]                                     # the frames a stride-2 conv keeps
        return torch.relu(y) * m, m


class STGCNPP(nn.Module):
    def __init__(self, feats="j", is2d=True, base=64, adaptive=True, drop=0.0):
        super().__init__()
        self.feats, self.is2d = feats.split(","), is2d
        A = torch.from_numpy(coco_graph())
        c_in = 3 * len(self.feats)
        self.data_bn = nn.BatchNorm1d(c_in * 17)                       # normalise every input number
        ch = [base] * 4 + [base * 2] * 3 + [base * 4] * 3              # channels of the 10 blocks
        self.blocks = nn.ModuleList([Block(c_in, base, A, residual=False, adaptive=adaptive)] +
                                    [Block(ch[i - 1], ch[i], A, 2 if i in (4, 7) else 1, adaptive=adaptive, drop=drop)
                                     for i in range(1, 10)])          # time halved at blocks 5 and 8
        self.head = nn.Linear(ch[-1], 1)

    def inputs(self, j, mask):
        """(B, T, 17, 3) -> (B, C, T, 17). j = joints, b = bones (joint - parent; in 2D the 3rd number stays a confidence)."""
        out = []
        for f in self.feats:
            if f == "j":
                out.append(j)
            else:
                b = j - j[:, :, PARENT]
                if self.is2d: b[..., 2] = (j[..., 2] + j[:, :, PARENT, 2]) / 2
                out.append(b)
        return (torch.cat(out, -1) * mask[..., None, None]).permute(0, 3, 1, 2).contiguous()

    def forward(self, x, mask):                                        # x (B, T, 51) from make_arrays, mask (B, T)
        B, T, _ = x.shape
        x = self.inputs(x.reshape(B, T, 17, 3), mask)                  # (B, C, T, V)
        C, V = x.shape[1], x.shape[3]
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(B, V * C, T)).view(B, V, C, T).permute(0, 2, 3, 1)
        m = mask[:, None, :, None]
        x = x * m
        for blk in self.blocks:
            x, m = blk(x, m)
        x = (x * m).sum((2, 3)) / (m.sum((2, 3)) * V)                  # mean over the real frames and all joints
        return self.head(x).squeeze(1)


DEV = torch.device("cpu")


def pick_device(name):
    if name != "auto": return torch.device(name)
    if torch.cuda.is_available(): return torch.device("cuda")          # Oscar / Colab
    if torch.backends.mps.is_available(): return torch.device("mps")   # Mac
    return torch.device("cpu")


def trim(x, m):
    """Cut a batch to its longest clip (the rest is padding)."""
    t = int(m.sum(1).max())
    return x[:, :t], m[:, :t]


def augment(x, flip_idx):
    """Mirror the skater (swap left/right joints, flip x), same as tcn.py."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    if flip.any():
        n = int(flip.sum())
        v = x[flip].view(n, x.shape[1], 17, 3)[:, :, flip_idx].clone()
        v[..., 0] *= -1
        x = x.clone(); x[flip] = v.view(n, x.shape[1], -1)
    return x


@torch.no_grad()
def predict(model, X, M, bs=128):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x, m = trim(torch.from_numpy(X[i:i + bs]).to(DEV), torch.from_numpy(M[i:i + bs]).to(DEV))
        out.append(torch.sigmoid(model(x, m)).cpu().numpy())
    return np.concatenate(out)


def run(seed, tr, va, te, a, fmt):
    torch.manual_seed(seed); np.random.seed(seed)
    model = STGCNPP(a.feats, FORMATS[fmt]["ndim"] == 2, a.base, not a.fixed_graph, a.drop).to(DEV)
    if seed == 0: print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, device {DEV}")
    if a.opt == "sgd": opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
    else: opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * math.ceil(len(tr[0]) / a.bs)) if a.cosine else None
    pos_w = torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=DEV)          # ~6: under-rotated jumps are rare
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(DEV) for t in tr)
    best, best_ep, best_state, wait = -1, 0, None, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); total = 0.0
        for idx in torch.randperm(len(Xtr)).split(a.bs):
            idx = idx.to(DEV)
            x, m = trim(Xtr[idx], Mtr[idx])
            loss = lossf(model(augment(x, FORMATS[fmt]["flip"]), m), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            if sched: sched.step()
            total += loss.item() * len(idx)
        ap = scores(va[2], predict(model, *va[:2]), 0.5)["pr_auc"]
        if ap > best:
            best, best_ep, wait = ap, ep + 1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        print(f"  epoch {ep + 1:2d}  loss {total / len(Xtr):.3f}  val PR-AUC {ap:.3f}  (best {best:.3f} @ {best_ep})"
              f"  {time.time() - t0:.0f}s", flush=True)
        if wait >= a.patience: break
    model.load_state_dict(best_state)
    pv, pt = predict(model, *va[:2]), predict(model, *te[:2])
    res = scores(te[2], pt, best_threshold(va[2], pv))
    res.update(epochs=ep + 1, best_epoch=best_ep, val_pr_auc=best)
    return res, pv, pt, best_state


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints_25fps_final.npz", help="file name in dataset/ours/ or dataset/ours/ablation/")
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"],
                    help="only use clips that exist in all these files (default: the team clip set)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3, help="weight decay")
    ap.add_argument("--cosine", action="store_true", help="cosine learning-rate decay")
    ap.add_argument("--base", type=int, default=64, help="channels of the first blocks (64 -> 128 -> 256)")
    ap.add_argument("--drop", type=float, default=0.0, help="dropout in every block")
    ap.add_argument("--feats", default="j", choices=["j", "b", "j,b"], help="input: joints, bones, or both")
    ap.add_argument("--fixed_graph", action="store_true", help="keep the skeleton graph fixed (not learned)")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--out", default="", help="results JSON (default: results/stgcn_<joints>_<options>.json)")
    ap.add_argument("--save_preds", default="auto", help="per-clip predictions CSV (default: results/preds/, '' = don't save)")
    ap.add_argument("--save_ckpt", default="", help="folder to save the best weights of every seed")
    a = ap.parse_args()
    fmt = guess_format(a.joints)
    assert fmt in ("coco2d", "coco3d"), "uses the COCO skeleton: joints_25fps*.npz or joints3d_sam3db.npz"
    DEV = pick_device(a.device)
    # options that differ from the defaults go into the file names, so different runs don't overwrite each other
    changed = [(k, v) for k, v in vars(a).items()
               if k not in ("joints", "same_clips_as", "device", "out", "save_preds", "save_ckpt") and v != ap.get_default(k)]
    flags = " ".join(f"--{k}" if v is True else f"--{k} {v}" for k, v in changed)
    name = f"stgcn_{os.path.splitext(a.joints)[0]}" + "".join(f"_{k}" if v is True else f"_{k}{v}" for k, v in changed)
    out_path = a.out or f"results/{name}.json"
    if a.save_preds == "auto": a.save_preds = f"results/preds/{name}.csv"

    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in a.same_clips_as:
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    tr, va, te = make_arrays(tr_rows, fmt), make_arrays(va_rows, fmt), make_arrays(test_rows, fmt)
    print(f"joints: {a.joints} ({fmt})  options: {flags or 'defaults'}")
    print(f"train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} jumps, "
          f"under-rotated: {tr[2].mean():.1%} / {va[2].mean():.1%} / {te[2].mean():.1%}")

    runs, PV, PT = [], [], []
    for s in range(a.seeds):
        t = time.time()
        r, pv, pt, state = run(s, tr, va, te, a, fmt)
        runs.append(r); PV.append(pv); PT.append(pt)
        print(f"seed {s}: test PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  F1 {r['f1']:.3f}  "
              f"val PR-AUC {r['val_pr_auc']:.3f} (epoch {r['best_epoch']})  ({time.time() - t:.0f}s)", flush=True)
        if a.save_ckpt:
            os.makedirs(a.save_ckpt, exist_ok=True)
            torch.save({k: v.cpu() for k, v in state.items()}, os.path.join(a.save_ckpt, f"seed{s}.pt"))
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)                            # seed ensemble: average the probabilities
    ens = scores(te[2], pt, best_threshold(va[2], pv)); ens["val_pr_auc"] = scores(va[2], pv, 0.5)["pr_auc"]

    k = ["pr_auc", "roc_auc", "precision", "recall", "f1", "val_pr_auc"]
    m = {x: float(np.mean([r[x] for r in runs])) for x in k}; sd = {x: float(np.std([r[x] for r in runs])) for x in k}
    base = baselines(train_rows, test_rows)
    print("\ntest set (binary: ok vs under-rotated)")
    print(f"{'':22s}{'PR-AUC':>8s}{'ROC-AUC':>9s}{'prec':>7s}{'recall':>8s}{'F1':>6s}{'val PR':>8s}")
    for nm, r in base.items():
        print(f"{nm:22s}{r['pr_auc']:8.3f}{r['roc_auc']:9.3f}{r['precision']:7.2f}{r['recall']:8.2f}{r['f1']:6.2f}")
    for nm, r in ((f"ST-GCN++ mean of {a.seeds}", m), ("  ± std", sd), (f"ensemble of {a.seeds}", ens)):
        print(f"{nm:22s}{r['pr_auc']:8.3f}{r['roc_auc']:9.3f}{r['precision']:7.2f}{r['recall']:8.2f}{r['f1']:6.2f}{r['val_pr_auc']:8.3f}")
    what = {"joints_25fps_final.npz": "2D final", "joints3d_sam3db.npz": "3D SAM 3D Body"}.get(a.joints, a.joints)
    opts = f" (`{flags}`)" if flags else ""
    print(f"\nREADME row:\n| ST-GCN++{opts} | {what} | {m['pr_auc']:.3f} ± {sd['pr_auc']:.3f} (ensemble {ens['pr_auc']:.3f}) "
          f"| {m['roc_auc']:.3f} | {m['f1']:.2f} |")

    if a.save_preds:                                                   # same CSV format as tcn_plus.py
        import pandas as pd
        rows = []
        for split, rs, P, y in (("val", va_rows, PV, va[2]), ("test", test_rows, PT, te[2])):
            for s, p in list(enumerate(P)) + [("mean", np.mean(P, 0))]:
                rows += [{"name": r["name"], "split": split, "jump": r["jump"], "label": r["label"], "under": int(yy),
                          "seed": s, "prob": float(pp)} for r, yy, pp in zip(rs, y, p)]
        os.makedirs(os.path.dirname(a.save_preds) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(a.save_preds, index=False)
        print(f"saved {len(rows)} predictions -> {a.save_preds}")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"model": "ST-GCN++", "args": vars(a), "n": {"train": len(tr_rows), "val": len(va_rows), "test": len(test_rows)},
               "runs": runs, "mean": m, "std": sd, "ensemble": ens, "baselines": base},
              open(out_path, "w"), indent=1, default=float)
    print(f"saved results -> {out_path}")


if __name__ == "__main__":
    main()
