"""Does the final model find under-rotation, or just a jump that went wrong?

The judges also give every jump an execution score from -5 to +5 (9 judges, FineFS "judge_score").
A jump with a fall or a shaky landing gets a low one even when it is fully rotated.
We compare the model's test scores with that execution score. No training, it only reads the
saved predictions and the FineFS annotations.

  python scripts/models/score_vs_goe.py          # -> results/score_vs_goe.json
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC, precision_recall_curve

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
GROUPS = [("-2 or lower (jump went wrong)", lambda j: j <= -2), ("between -2 and 0", lambda j: (j > -2) & (j < 0)), ("0 or higher (clean)", lambda j: j >= 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/combos/preds/solo_plus_combinations.csv")
    ap.add_argument("--out", default="results/score_vs_goe.json")
    a = ap.parse_args()

    p = pd.read_csv(os.path.join(ROOT, a.preds)); p = p[p.seed.astype(str) == "mean"]      # seed ensemble
    judge = {}
    for name in p.name:                                                                     # name = s<program>_<element>
        prog, el = name[1:].split("_")
        if prog not in judge: judge[prog] = json.load(open(os.path.join(ROOT, "dataset/original/annotation", prog + ".json")))["executed_element"]
    p["judge"] = [float(np.mean(judge[n[1:].split("_")[0]][n.split("_")[1]]["judge_score"])) for n in p.name]
    v, t = p[p.split == "val"], p[p.split == "test"].copy()
    pr, rc, th = precision_recall_curve(v.under, v.prob); thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])]
    t["flag"] = t.prob >= thr; u = t.under == 1
    res = {"threshold": float(thr), "groups": {}, "outcomes": {}}

    print(f"test: {len(t)} jumps, {int(u.sum())} under-rotated, {int(t.flag.sum())} flagged (threshold from val)")
    print(f"execution score, mean: under-rotated {t.judge[u].mean():+.2f}, ok {t.judge[~u].mean():+.2f}")
    res["spearman_ok"] = float(spearmanr(t.prob[~u], t.judge[~u])[0])
    print(f"ok jumps only: rank correlation between model score and execution score {res['spearman_ok']:+.2f}")
    print(f"\n{'execution score':32s}{'jumps':>6s}{'under':>6s}   caught   false alarms   ROC-AUC under vs ok (all jumps {AUC(t.under, t.prob):.3f})")
    for name, inside in GROUPS:
        s = t[inside(t.judge)]
        su = s.under == 1
        r = dict(jumps=len(s), under=int(su.sum()), caught=int((s.flag & su).sum()), false_alarms=int((s.flag & ~su).sum()), ok=int((~su).sum()), roc_auc=float(AUC(s.under, s.prob)))
        res["groups"][name] = r
        print(f"{name:32s}{r['jumps']:6d}{r['under']:6d}   {r['caught']:2d} of {r['under']:2d}   {r['false_alarms']:2d} of {r['ok']:3d}      {r['roc_auc']:.3f}")
    print(f"\n{'':14s}{'jumps':>6s}  mean execution score   went wrong (-2 or lower)")
    for name, s in [("caught", t[t.flag & u]), ("missed", t[~t.flag & u]), ("false alarm", t[t.flag & ~u]), ("correct ok", t[~t.flag & ~u])]:
        r = dict(jumps=len(s), judge=float(s.judge.mean()), went_wrong=int((s.judge <= -2).sum())); res["outcomes"][name] = r
        print(f"{name:14s}{r['jumps']:6d}  {r['judge']:+.2f}                  {r['went_wrong']} of {r['jumps']}")
    json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
