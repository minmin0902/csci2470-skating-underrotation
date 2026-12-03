"""How well a model tells each under-rotation level (q / < / <<) apart from ok, on the test set.

Works on any prediction CSV in the team format (name, split, jump, label, under, seed, prob), so every model can be
checked the same way. For the seed-mean ("ensemble") rows it prints:
  mean prob   average predicted probability of the jumps with that mark
  AUC vs ok   ROC-AUC of that level against the ok jumps: can the model tell a q (or <, <<) from an ok jump?
  recall      share of that level flagged at the threshold picked on val (best F1); "ok flagged" = false alarms
  spearman    rank correlation between level (q=1, <=2, <<=3) and probability among the under-rotated test jumps:
              above 0 means more severe under-rotations get higher scores
and below it the AUCs and spearman as mean ± std over the single seeds.
Test has 14 q, 60 < and 18 << jumps, so a per-level AUC moves by about ±0.07 from noise alone.

python scripts/analysis/label_levels.py results/preds/bigru_3d.csv results/preds/bigru_2d.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
from common import best_threshold  # noqa: E402

LEVELS = ["ok", "q", "<", "<<"]
SEVERITY = {"q": 1, "<": 2, "<<": 3}


def level_stats(d, thr=None):
    """d: the test rows of one seed (or of the seed mean)."""
    ok = d[d.label == "ok"].prob.values
    out = {f"mean_{l}": d[d.label == l].prob.mean() for l in LEVELS}
    for l in LEVELS[1:]:
        p = d[d.label == l].prob.values
        out[f"auc_{l}"] = roc_auc_score(np.r_[np.zeros(len(ok)), np.ones(len(p))], np.r_[ok, p])
        if thr is not None:
            out[f"recall_{l}"] = float((p >= thr).mean())
    pos = d[d.label != "ok"]
    out["spearman"] = spearmanr(pos.label.map(SEVERITY), pos.prob).correlation
    if thr is not None:
        out["ok_flagged"] = float((ok >= thr).mean())
    return out


def analyse(path):
    """Ensemble stats (with the val threshold) and per-seed mean ± std, for one prediction CSV."""
    d = pd.read_csv(path)
    d["seed"] = d.seed.astype(str)
    ens = d[d.seed == "mean"]
    va, te = ens[ens.split == "val"], ens[ens.split == "test"]
    out = level_stats(te, best_threshold(va.under.values, va.prob.values))
    per_seed = [level_stats(d[(d.seed == s) & (d.split == "test")]) for s in sorted(set(d.seed) - {"mean"})]
    for k in ("auc_q", "auc_<", "auc_<<", "spearman"):
        v = [r[k] for r in per_seed]
        out[f"{k}_seeds"], out[f"{k}_seeds_std"] = float(np.mean(v)), float(np.std(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", help="prediction CSVs (team format)")
    ap.add_argument("--csv", default="", help="also write one row per file to this CSV")
    a = ap.parse_args()
    rows = []
    print(f"{'':34s}{'mean prob: ok     q     <    <<':>34s}{'AUC vs ok: q     <    <<':>28s}"
          f"{'recall: q     <    <<':>25s}{'ok flagged':>12s}{'spearman':>10s}")
    for p in a.preds:
        r = {"file": p, **analyse(p)}
        rows.append(r)
        name = os.path.splitext(os.path.basename(p))[0][:32]
        print(f"{name:34s}{'':9s}" + "".join(f"{r['mean_' + l]:6.2f}" for l in LEVELS) + f"{'':10s}"
              + "".join(f"{r['auc_' + l]:6.2f}" for l in LEVELS[1:]) + f"{'':7s}"
              + "".join(f"{r['recall_' + l]:6.2f}" for l in LEVELS[1:]) + f"{r['ok_flagged']:12.2f}{r['spearman']:10.2f}")
        print(f"{'  single seeds, mean ± std':34s}{'':34s}{'':4s}"
              + "  ".join(f"{r[f'auc_{l}_seeds']:.2f}±{r[f'auc_{l}_seeds_std']:.2f}" for l in LEVELS[1:])
              + f"{'':41s}{r['spearman_seeds']:.2f}±{r['spearman_seeds_std']:.2f}")
    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, index=False)
        print(f"saved -> {a.csv}")


if __name__ == "__main__":
    main()
