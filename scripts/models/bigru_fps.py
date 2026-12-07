"""Do more frames at the landing help? Same 1-second window (flight + landing), 25 / 50 / 100 fps.

rife_landing.py made the window 100 fps with RIFE and extract_3d_landing.py got 3D joints on every frame.
Here one BiGRU is trained per frame rate on exactly the same clips and the same window (solo jumps, same split):
  25 fps           every 4th frame = the real video frames
  50 fps           every 2nd frame = real frames + 1 RIFE frame in every gap
  100 fps          all frames      = real frames + 3 RIFE frames in every gap
  25 fps, stretched   the 25 fps joints, linearly interpolated to 97 frames. No new information, only a longer
                      sequence, so it shows whether a gain comes from RIFE or just from the length.
A frame rate is skipped when its joints are not extracted yet (pack_landing.py prints how far it is).

  python scripts/data/pack_landing.py && python scripts/models/bigru_fps.py          # -> results/fps/
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AUC

import bigru_feet as F
from bigru_combos import boot_diff
from common import load_dataset, val_split, best_threshold, scores, normalize, is_under
from dataset import joints_path


def stretch(k, n):
    t = np.linspace(0, len(k) - 1, n); f = k.reshape(len(k), -1)
    return np.stack([np.interp(t, np.arange(len(k)), f[:, c]) for c in range(f.shape[1])], 1).reshape(n, *k.shape[1:])


def arrays(rows, land, variant, J, max_t=100):
    X = np.zeros((len(rows), max_t, J, 3), np.float32); M = np.zeros((len(rows), max_t), np.float32)
    for i, r in enumerate(rows):
        k = land[r["name"]][0][:, :J].astype(np.float32)
        k = {"25 fps": k[::4], "50 fps": k[::2], "100 fps": k, "25 fps, stretched": stretch(k[::4], len(k))}[variant]
        k = normalize(k, "coco3d"); X[i, :len(k)] = k; M[i, :len(k)] = 1
    return X.reshape(len(rows), max_t, -1), M, np.array([is_under(r["label"]) for r in rows], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--land", default="joints3d_land100.npz"); ap.add_argument("--joints_n", type=int, default=17, help="17, or 23 to add the feet")
    ap.add_argument("--variants", nargs="*", default=["25 fps", "25 fps, stretched", "50 fps", "100 fps"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", default="results/fps")
    a = ap.parse_args()

    z = np.load(joints_path(a.land)); offs, K, D = z["offsets"], z["kpts"], z["done"]
    land = {n: (K[offs[i]:offs[i + 1]], D[offs[i]:offs[i + 1]]) for i, n in enumerate(z["names"])}
    need = {"25 fps": 4, "25 fps, stretched": 4, "50 fps": 2, "100 fps": 1}
    ready = lambda n, step: n in land and len(land[n][1]) >= 13 and land[n][1][::step].all()
    train_rows, test_rows = load_dataset("train", joints=a.same_clips_as[-1]), load_dataset("test", joints=a.same_clips_as[-1])
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    n_all = len(train_rows) + len(test_rows); variants = []
    for v in a.variants:
        share = np.mean([ready(r["name"], need[v]) for r in train_rows + test_rows])
        if share >= 0.97: variants.append(v)
        else: print(f"skip {v}: joints ready for only {share:.0%} of the clips")
    step = min(need[v] for v in variants)                                   # every variant uses the same clips
    train_rows = [r for r in train_rows if ready(r["name"], step)]; test_rows = [r for r in test_rows if ready(r["name"], step)]
    tr_rows, va_rows = val_split(train_rows)
    jt = np.array([F.judge(r["name"]) for r in test_rows]); wrong = jt <= -2
    print(f"{len(train_rows) + len(test_rows)} of {n_all} clips used: train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} "
          f"({int(sum(is_under(r['label']) for r in test_rows))} under-rotated), {a.joints_n} joints, window = flight + landing (1 s)", flush=True)
    print(f"\n{'input':20s}{'frames':>7s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}   went-wrong jumps only: ROC-AUC   caught / false alarms")
    res, ens = {}, {}; os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    for v in variants:
        tr, va, te = (arrays(rs, land, v, a.joints_n) for rs in (tr_rows, va_rows, test_rows)); y = te[2]; P, PV = [], []
        for s in range(a.seeds):
            m = F.train(s, tr, va, a, a.joints_n); PV.append(F.predict(m, *va[:2])); P.append(F.predict(m, *te[:2]))
        pv, pt = np.mean(PV, 0), np.mean(P, 0); ens[v] = pt; flag = pt >= best_threshold(va[2], pv); u = y == 1
        prs = [scores(y, p, 0.5)["pr_auc"] for p in P]; wr = [float(AUC(y[wrong], p[wrong])) for p in P]
        res[v] = dict(frames=int(np.median(te[1].sum(1))), pr_auc=prs, ensemble=scores(y, pt, 0.5)["pr_auc"], roc_auc=float(np.mean([AUC(y, p) for p in P])),
                      val_pr_auc=float(np.mean([scores(va[2], p, 0.5)["pr_auc"] for p in PV])), wrong_roc=float(AUC(y[wrong], pt[wrong])),
                      wrong_roc_seeds=wr, caught=int((flag & u).sum()), false=int((flag & ~u).sum()))
        r = res[v]
        print(f"{v:20s}{r['frames']:7d}{np.mean(prs):10.3f} ± {np.std(prs):.3f}{r['ensemble']:10.3f}{r['roc_auc']:9.3f}{r['val_pr_auc']:8.3f}"
              f"   {r['wrong_roc']:.3f} (seeds {np.mean(wr):.3f} ± {np.std(wr):.3f})   {r['caught']} of {int(u.sum())} / {r['false']}", flush=True)
        pd.DataFrame({"name": [t["name"] for t in test_rows], "under": y.astype(int), "judge": jt, "prob": pt}).to_csv(
            os.path.join(a.out, "preds", v.replace(" ", "_").replace(",", "") + ".csv"), index=False)
    print()
    for v in variants[1:]:
        d, ci = boot_diff(y, ens[variants[0]], ens[v]); res[f"{v} vs {variants[0]}"] = dict(diff=d, ci=list(ci))
        print(f"ensemble, same test jumps: {v} vs {variants[0]}: PR-AUC {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/")


if __name__ == "__main__":
    main()
