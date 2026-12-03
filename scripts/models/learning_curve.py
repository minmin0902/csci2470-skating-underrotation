"""Learning curve: would more training data help? Train BiGRU on 25 / 50 / 75 / 100% of the training programs.

Val and test stay the same for every fraction, only the training set shrinks (whole programs are dropped,
a different random subset for every seed). If test PR-AUC keeps rising up to 100%, more data (e.g. the jumps
inside combos) should help. If it is flat, the limit is what the joints show, not how many jumps we have.

python scripts/models/learning_curve.py                       # 3D, 5 seeds, fractions 0.25 0.5 0.75 1
python scripts/models/learning_curve.py --joints joints_25fps_final.npz --layers 1
"""
import argparse, json, os, time
import numpy as np
import torch

import bigru
from common import load_dataset, val_split, best_threshold, scores, guess_format
from tcn_plus import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db.npz")
    ap.add_argument("--fracs", type=float, nargs="*", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="results/learning_curve.json")
    a = ap.parse_args()
    a.vel = a.angles = a.meta = False; a.val_only = False; a.log_epochs = False
    if a.threads: torch.set_num_threads(a.threads)

    files, fmts = [a.joints], [guess_format(a.joints)]
    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    cut = lambda t: (t[0], t[1], t[2][:, :0], t[3])
    tr, va, te = (cut(build(r, files, fmts, {})) for r in (tr_rows, va_rows, test_rows))
    progs = np.array(sorted({r["sample"] for r in tr_rows})); prog_of = np.array([r["sample"] for r in tr_rows])
    print(f"{a.joints}: train {len(tr_rows)} jumps ({int(tr[3].sum())} under-rotated, {len(progs)} programs) / "
          f"val {len(va_rows)} / test {len(test_rows)}", flush=True)

    out = {}
    print(f"{'train':>6s}{'jumps':>7s}{'under':>7s}{'test PR-AUC':>16s}{'ensemble':>10s}{'val PR':>8s}")
    for frac in a.fracs:
        res, PV, PT, n, npos, t0 = [], [], [], [], [], time.time()
        for s in range(a.seeds):
            keep = progs if frac >= 1 else np.random.default_rng(1000 + s).choice(progs, int(round(len(progs) * frac)), replace=False)
            idx = np.isin(prog_of, keep)
            sub = tuple(t[idx] for t in tr)
            r, pv, pt = bigru.run(s, sub, va, te, a, fmts, 0)
            res.append(r); PV.append(pv); PT.append(pt); n.append(int(idx.sum())); npos.append(int(sub[3].sum()))
        p = [r["pr_auc"] for r in res]
        ens = scores(te[3], np.mean(PT, 0), best_threshold(va[3], np.mean(PV, 0)))["pr_auc"]
        out[frac] = dict(jumps=n, under=npos, test_pr_auc=p, ensemble=ens, val_pr_auc=[r["val_pr_auc"] for r in res])
        print(f"{frac:6.0%}{np.mean(n):7.0f}{np.mean(npos):7.0f}{np.mean(p):10.3f} ± {np.std(p):.3f}{ens:10.3f}"
              f"{np.mean(out[frac]['val_pr_auc']):8.3f}   ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1, default=float)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
