"""Does adding the jump combinations to the training set help? BiGRU 3D, solo jumps only vs solo + combinations.

A combination clip holds 2-3 jumps and its label is "at least one of them is under-rotated" (clips_combos.csv).
Val and test stay the same solo jumps as every other row of the README table, so the numbers are comparable.
Combinations from the programs that val_split holds out are not used, so val stays unseen.

  python scripts/data/pack_sam3d.py --csv ~/skate/data/clips_combos.csv --src ~/skate/data/joints3d_sam3db_combos \
         --out dataset/ours/joints3d_sam3db_combos.npz          # first, on Oscar
  python scripts/models/bigru_combos.py                          # both runs, 5 seeds each, same job
"""
import argparse, json, os
import numpy as np, pandas as pd
import torch

import bigru
from common import load_dataset, val_split, best_threshold, scores, make_arrays, guess_format
from dataset import ROOT, joints_path


def load_combos(joints, csv):
    z = np.load(joints_path(joints)); kpts, offs = z["kpts"], z["offsets"]
    idx = {n: i for i, n in enumerate(z["names"])}
    c = pd.read_csv(os.path.join(ROOT, csv), keep_default_na=False)
    c = c[(c["split"] == "train") & (c["invalid"] == 0) & c["name"].isin(idx)]
    return [dict(r, kpts=kpts[offs[idx[r["name"]]]:offs[idx[r["name"]] + 1]].astype(np.float32)) for r in c.to_dict("records")]


def arrays(rows, fmt):
    X, M, y = make_arrays(rows, fmt)
    return X, M, np.zeros((len(rows), 0), np.float32), y


def boot_diff(y, a, b, n=4000, seed=0):
    from sklearn.metrics import average_precision_score as ap
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum(): d.append(ap(y[i], b[i]) - ap(y[i], a[i]))
    return ap(y, b) - ap(y, a), np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db.npz")
    ap.add_argument("--combos", default="joints3d_sam3db_combos.npz"); ap.add_argument("--combos_csv", default="clips_combos.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", default="results/combos")
    a = ap.parse_args()
    a.vel = a.angles = a.meta = False; a.val_only = False; a.log_epochs = False

    fmt = guess_format(a.joints)
    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    val_progs = {r["sample"] for r in va_rows}
    combos = [r for r in load_combos(a.combos, a.combos_csv) if r["sample"] not in val_progs]
    solo, va, te = arrays(tr_rows, fmt), arrays(va_rows, fmt), arrays(test_rows, fmt)
    cb = arrays(combos, fmt)
    both = tuple(np.concatenate([s, c]) for s, c in zip(solo, cb))
    print(f"solo train {len(tr_rows)} jumps ({int(solo[3].sum())} under-rotated) / val {len(va_rows)} / test {len(test_rows)}")
    print(f"combinations added: {len(combos)} clips, {int(cb[3].sum())} with an under-rotated jump "
          f"(median {int(np.median([len(r['kpts']) for r in combos]))} frames, solo {int(np.median([len(r['kpts']) for r in tr_rows]))})", flush=True)

    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    res, ens_p = {}, {}
    print(f"\n{'train on':24s}{'clips':>7s}{'under':>7s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}")
    for name, tr in (("solo only", solo), ("solo + combinations", both)):
        runs, PV, PT = [], [], []
        for s in range(a.seeds):
            r, pv, pt = bigru.run(s, tr, va, te, a, [fmt], 0)
            runs.append(r); PV.append(pv); PT.append(pt)
        pv, pt = np.mean(PV, 0), np.mean(PT, 0)
        ens = scores(te[3], pt, best_threshold(va[3], pv)); ens_p[name] = pt
        p = [r["pr_auc"] for r in runs]
        res[name] = dict(clips=len(tr[0]), under=int(tr[3].sum()), runs=runs, ensemble=ens)
        print(f"{name:24s}{len(tr[0]):7d}{int(tr[3].sum()):7d}{np.mean(p):10.3f} ± {np.std(p):.3f}{ens['pr_auc']:10.3f}"
              f"{np.mean([r['roc_auc'] for r in runs]):9.3f}{np.mean([r['val_pr_auc'] for r in runs]):8.3f}", flush=True)
        rows = []
        for split, rs, P, y in (("val", va_rows, PV, va[3]), ("test", test_rows, PT, te[3])):
            for s, q in list(enumerate(P)) + [("mean", np.mean(P, 0))]:
                rows += [{"name": r["name"], "split": split, "jump": r["jump"], "label": r["label"], "under": int(yy),
                          "seed": s, "prob": float(pp)} for r, yy, pp in zip(rs, y, q)]
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "preds", name.replace(" ", "_").replace("+", "plus") + ".csv"), index=False)

    d, ci = boot_diff(te[3], ens_p["solo only"], ens_p["solo + combinations"])
    print(f"\nensemble, same test jumps: combinations change PR-AUC by {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f}, bootstrap over test jumps)")
    json.dump({"args": vars(a), "results": res, "paired_diff": d, "paired_ci": list(ci)}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/")


if __name__ == "__main__":
    main()
