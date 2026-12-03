"""BiGRU on joints: ok vs under-rotated (same data / split / metrics / training loop as tcn.py).

A bidirectional GRU reads the jump forwards and backwards, so every frame's state sees both what came
before it (takeoff) and after it (landing). Each clip is packed to its real length, so the backward GRU
starts at the clip's last real frame, not at the zero padding (clips are padded to 225 frames, most are
much shorter). Masked mean+max pooling over time and one output logit, the same head as the TCN.

Extra inputs come from tcn_plus.Features, so --vel / --angles / --meta / --joints2 mean exactly what
they mean for TCN+ (see tcn_plus.py).

Finer labels (results/bigru_labels/notes.md): the judges' mark says how much rotation was missing,
ok < q < '<' < '<<', but the binary target lumps q, '<' and '<<' together.
  --target ordinal   one severity score s and a learned cut-off per level: the logits for "at least q",
                     "at least <" and "at least <<" are s + cut_k (CORAL-style), trained with one BCE per cut-off.
                     "At least q" is exactly the binary target, so it is the score that gets evaluated.
  --aux W            keep the binary head and add the same ordinal head next to it, with loss weight W.
Either way the reported numbers are the usual binary PR-AUC / ROC-AUC / F1.
Choose settings with --val_only (prints val PR-AUC only, the test set is never touched), then run the
final 5 seeds once with the chosen settings. bigru_sweep.py runs both steps (on Oscar: sbatch slurm/bigru.sh);
see results/bigru/notes.md. --jobs 5 trains the 5 seeds at once in separate processes.

python scripts/models/bigru.py --val_only --seeds 3 --hidden 128     # tuning on val
python scripts/models/bigru.py --layers 1 --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_2d.csv
python scripts/models/bigru.py --joints joints3d_sam3db.npz --seeds 5 \
    --same_clips_as joints_25fps_final.npz joints3d_sam3db.npz --save_preds results/preds/bigru_3d.csv
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from common import load_dataset, val_split, best_threshold, scores, baselines, FORMATS, guess_format
from tcn_plus import Features, build

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU on Oscar, CPU anywhere else
LEVELS = {"ok": 0, "q": 1, "<": 2, "<<": 3}  # judges' marks, from fully rotated to most under-rotated


class BiGRU(nn.Module):
    def __init__(self, parts, vel=False, angles=False, n_meta=0, hidden=64, layers=2, drop=0.2, target="binary", aux=False):
        super().__init__()
        self.target, self.aux = target, aux
        self.feat = Features(parts, vel, angles)
        with torch.no_grad():
            c_in = self.feat(torch.zeros(1, 4, 51 * len(parts)), torch.ones(1, 4)).shape[-1]
        self.inp = nn.Sequential(nn.Linear(c_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden + n_meta, 1))
        # created after everything else and the cut-offs without random numbers, so a seed starts from the same weights
        if target == "ordinal":
            self.cuts = nn.Parameter(torch.tensor([0.0, -1.0, -2.0]))  # "at least q / < / <<"
        if aux:
            self.aux_head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden + n_meta, 1))
            self.aux_cuts = nn.Parameter(torch.tensor([0.0, -1.0, -2.0]))

    def forward(self, x, mask, z):
        """x (B,T,C), mask (B,T): 1 on the clip's real frames (always a prefix), z (B,n_meta).
        Returns logits (B,K); column 0 is the score for "under-rotated" (binary: K=1, ordinal: K=3, aux: K=4)."""
        h = self.inp(self.feat(x, mask))
        lengths = mask.sum(1).long().clamp(min=1).cpu()
        T = int(lengths.max())  # no need to run the GRU past the longest clip in the batch
        packed = pack_padded_sequence(h[:, :T], lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)  # (B,T,2H), zeros after each clip ends
        m = mask[:, :T, None]
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1)
        mx = out.masked_fill(m == 0, -1e9).max(1).values
        f = torch.cat([mean, mx, z], 1)
        s = self.head(f)  # (B,1)
        if self.target == "ordinal":
            return s + self.cuts  # at least q, at least <, at least <<
        if self.aux:
            return torch.cat([s, self.aux_head(f) + self.aux_cuts], 1)
        return s


def augment(x, flips):
    """Mirror the skater in every joints part (swap left/right joints, flip x). Under-rotation doesn't depend on spin direction."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    if flip.any():
        n = int(flip.sum())
        v = x[flip].view(n, x.shape[1], len(flips), 17, 3).clone()
        for p, perm in enumerate(flips):
            v[:, :, p] = v[:, :, p, perm]
        v[..., 0] *= -1
        x = x.clone(); x[flip] = v.view(n, x.shape[1], -1)
    return x


def _set_threads(n):
    torch.set_num_threads(n)


@torch.no_grad()
def predict(model, X, M, Z, bs=256):
    model.eval()
    return np.concatenate([torch.sigmoid(model(*(torch.from_numpy(t[i:i + bs]).to(DEV) for t in (X, M, Z)))[:, 0]).cpu().numpy()
                           for i in range(0, len(X), bs)])


def run(seed, tr, va, te, a, parts, n_meta):
    """tr = (X, M, Z, y) or (X, M, Z, y, level), level 0 ok, 1 q, 2 <, 3 << (needed for --target ordinal / --aux).
    Callers that don't set a.target / a.aux (e.g. learning_curve.py) get the binary target, as before."""
    target, aux = getattr(a, "target", "binary"), getattr(a, "aux", 0.0)
    torch.manual_seed(seed); np.random.seed(seed)
    model = BiGRU(parts, a.vel, a.angles, n_meta, a.hidden, a.layers, a.drop, target, aux > 0).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    pos_w = torch.tensor((1 - tr[3].mean()) / tr[3].mean(), device=DEV)  # ~6: under-rotated jumps are rare
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)  # same weight for every cut-off, so "at least q" matches binary
    Xtr, Mtr, Ztr, ytr = (torch.from_numpy(t).to(DEV) for t in tr[:4])
    if len(tr) > 4:
        Ltr = torch.from_numpy(tr[4]).to(DEV)
    else:
        assert target == "binary" and aux == 0, "--target ordinal / --aux need the levels: tr = (X, M, Z, y, level)"
        Ltr = ytr.long()
    cut_levels = torch.arange(1, 4, device=DEV)

    def loss_of(logits, y, level):
        at_least = (level[:, None] >= cut_levels).float()  # (B,3): at least q / < / <<
        if target == "ordinal":
            return lossf(logits, at_least)
        loss = lossf(logits[:, 0], y)
        return loss + aux * lossf(logits[:, 1:], at_least) if aux > 0 else loss

    flips = [FORMATS[f]["flip"] for f in parts]
    best, best_ep, best_state, wait, t0 = -1, 0, None, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            loss = loss_of(model(augment(Xtr[idx], flips), Mtr[idx], Ztr[idx]), ytr[idx], Ltr[idx])
            opt.zero_grad(); loss.backward()
            if a.clip > 0: nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
        ap = scores(va[3], predict(model, *va[:3]), 0.5)["pr_auc"]
        if ap > best:
            best, best_ep, best_state, wait = ap, ep + 1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        if a.log_epochs:
            print(f"  seed {seed} epoch {ep + 1}: val pr_auc {ap:.3f}, best {best:.3f} @ {best_ep} ({time.time() - t0:.0f}s)", flush=True)
        if wait >= a.patience: break
    model.load_state_dict(best_state)
    pv = predict(model, *va[:3])
    res = {"val_pr_auc": best, "epochs": ep + 1, "best_epoch": best_ep}
    if a.val_only:
        return res, pv, None
    pt = predict(model, *te[:3])
    res = {**scores(te[3], pt, best_threshold(va[3], pv)), **res}
    return res, pv, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints_25fps_final.npz", help="file name in dataset/ours/ or dataset/ours/ablation/")
    ap.add_argument("--joints2", default="", help="second joints file, put next to the first (e.g. joints3d_sam3db.npz)")
    ap.add_argument("--meta", action="store_true"); ap.add_argument("--vel", action="store_true")
    ap.add_argument("--angles", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--seed_from", type=int, default=0, help="first seed")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping (0 = off)")
    ap.add_argument("--target", default="binary", choices=["binary", "ordinal"],
                    help="ordinal: train on the level ok < q < '<' < '<<' (see the top of this file)")
    ap.add_argument("--aux", type=float, default=0.0, help="weight of an extra ordinal head next to the binary one (0 = none)")
    ap.add_argument("--same_clips_as", nargs="*", default=[], help="only use clips that exist in all these joints files (fair comparison)")
    ap.add_argument("--val_only", action="store_true", help="tuning: train + report val PR-AUC only, never look at test")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default; 1 per process with --jobs)")
    ap.add_argument("--jobs", type=int, default=1, help="train this many seeds at once in separate processes (also on one GPU)")
    ap.add_argument("--log_epochs", action="store_true", help="print val PR-AUC after every epoch")
    ap.add_argument("--out", default="", help="JSON with every seed's numbers (default: results/bigru_<joints>.json, not written for --val_only)")
    ap.add_argument("--save_preds", default="", help="CSV with every val/test clip's predicted probability, per seed and seed mean")
    a = ap.parse_args()
    assert not (a.target == "ordinal" and a.aux > 0), "--aux adds an ordinal head to the binary target; not with --target ordinal"
    if a.threads: torch.set_num_threads(a.threads)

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
    level = np.array([LEVELS[r["label"]] for r in tr_rows])
    assert (tr[3] == (level > 0)).all(), "levels and binary labels are out of line"
    tr = (*tr, level)
    opts = "".join(f" {o}" for o in ("meta", "vel", "angles") if getattr(a, o))
    opts += " ordinal" if a.target == "ordinal" else f" aux{a.aux:g}" if a.aux > 0 else ""
    tag = "+".join(files) + opts + f" h{a.hidden} L{a.layers} drop{a.drop} lr{a.lr}"
    print(f"BiGRU setting: {tag} ({', '.join(fmts)}){'  [val only]' if a.val_only else ''}")
    print(f"train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} jumps, "
          f"under-rotated: {tr[3].mean():.1%} / {va[3].mean():.1%} / {te[3].mean():.1%}", flush=True)

    runs, PV, PT = [], [], []
    seeds = list(range(a.seed_from, a.seed_from + a.seeds))

    def report(s, r, secs):
        test_part = "" if a.val_only else f"test pr_auc {r['pr_auc']:.3f} roc {r['roc_auc']:.3f} f1 {r['f1']:.3f} "
        print(f"seed {s}: {test_part}val pr_auc {r['val_pr_auc']:.3f} (best epoch {r['best_epoch']}/{r['epochs']}, "
              f"{secs:.0f}s)", flush=True)
    if a.jobs > 1:  # CPU speed-up: seeds in separate processes, each with --threads threads (default 1)
        import multiprocessing as mp
        t = time.time()
        with mp.get_context("spawn").Pool(a.jobs, initializer=_set_threads, initargs=(a.threads or 1,)) as pool:
            outs = pool.starmap(run, [(s, tr, va, te, a, fmts, n_meta) for s in seeds])
        for s, (r, pv, pt) in zip(seeds, outs):
            runs.append(r); PV.append(pv); PT.append(pt); report(s, r, time.time() - t)
    else:
        for s in seeds:
            t = time.time(); r, pv, pt = run(s, tr, va, te, a, fmts, n_meta)
            runs.append(r); PV.append(pv); PT.append(pt); report(s, r, time.time() - t)
    pv = np.mean(PV, 0)
    val_ens = scores(va[3], pv, 0.5)["pr_auc"]
    v = [r["val_pr_auc"] for r in runs]
    if a.val_only:
        print(f"\nval PR-AUC: {np.mean(v):.3f} ± {np.std(v):.3f} (ensemble {val_ens:.3f})")
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump({"setting": tag, "args": vars(a), "runs": runs, "val_ensemble": val_ens}, open(a.out, "w"), indent=1, default=float)
        return

    pt = np.mean(PT, 0)
    ens = scores(te[3], pt, best_threshold(va[3], pv)); ens["val_pr_auc"] = val_ens
    k = ["pr_auc", "roc_auc", "precision", "recall", "f1", "val_pr_auc"]
    m = {x: np.mean([r[x] for r in runs]) for x in k}; sd = {x: np.std([r[x] for r in runs]) for x in k}
    base = baselines(train_rows, test_rows)
    print(f"\ntest set (binary: ok vs under-rotated)")
    print(f"{'':22s}{'PR-AUC':>8s}{'ROC-AUC':>9s}{'prec':>7s}{'recall':>8s}{'F1':>6s}{'val PR':>8s}")
    for name, r in base.items():
        print(f"{name:22s}{r['pr_auc']:8.3f}{r['roc_auc']:9.3f}{r['precision']:7.2f}{r['recall']:8.2f}{r['f1']:6.2f}")
    print(f"{'BiGRU mean of ' + str(a.seeds):22s}{m['pr_auc']:8.3f}{m['roc_auc']:9.3f}{m['precision']:7.2f}{m['recall']:8.2f}{m['f1']:6.2f}{m['val_pr_auc']:8.3f}")
    print(f"{' ± std':22s}{sd['pr_auc']:8.3f}{sd['roc_auc']:9.3f}{sd['precision']:7.2f}{sd['recall']:8.2f}{sd['f1']:6.2f}{sd['val_pr_auc']:8.3f}")
    print(f"{'BiGRU ensemble of ' + str(a.seeds):22s}{ens['pr_auc']:8.3f}{ens['roc_auc']:9.3f}{ens['precision']:7.2f}{ens['recall']:8.2f}{ens['f1']:6.2f}{ens['val_pr_auc']:8.3f}")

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
    out_path = a.out or "results/bigru_" + "+".join(os.path.splitext(f)[0] for f in files) + opts.replace(" ", "_") + ".json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"setting": tag, "args": vars(a), "runs": runs, "ensemble": ens, "baselines": base},
              open(out_path, "w"), indent=1, default=float)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
