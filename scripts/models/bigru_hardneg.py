"""Can we stop the model from calling every jump that went wrong "under-rotated"?

score_vs_goe.py showed that most false alarms are fully rotated jumps that went wrong (fall, shaky landing).
Here the same final model (BiGRU 3D, solo + combinations) is trained with a bigger loss weight on exactly those
jumps in the training set: label ok, mean execution score of the judges -2 or lower. Weight 1 = the normal model.

  python scripts/models/bigru_hardneg.py          # weights 1 / 3 / 6, 5 seeds each -> results/hardneg/
"""
import argparse, json, os
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score as AUC

from bigru import BiGRU, DEV, augment, predict
from bigru_combos import load_combos, arrays, boot_diff
from common import load_dataset, val_split, best_threshold, scores, guess_format, FORMATS
from dataset import ROOT

_ann = {}
def judge(name):                         # mean execution score of the 9 judges, name = s<program>_<element>
    prog, el = name[1:].split("_")
    if prog not in _ann: _ann[prog] = json.load(open(os.path.join(ROOT, "..", "original", "annotation", prog + ".json")))["executed_element"]
    return float(np.mean(_ann[prog][el]["judge_score"]))


def train(seed, tr, w, va, a, fmt):
    torch.manual_seed(seed); np.random.seed(seed)
    model = BiGRU([fmt], False, False, 0, a.hidden, a.layers, a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - tr[3].mean()) / tr[3].mean(), device=DEV), reduction="none")
    Xtr, Mtr, Ztr, ytr = (torch.from_numpy(t).to(DEV) for t in tr); wtr = torch.from_numpy(w).to(DEV)
    flips = [FORMATS[fmt]["flip"]]; best, state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            loss = (lossf(model(augment(Xtr[idx], flips), Mtr[idx], Ztr[idx])[:, 0], ytr[idx]) * wtr[idx]).sum() / wtr[idx].sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
        ap = scores(va[3], predict(model, *va[:3]), 0.5)["pr_auc"]
        if ap > best: best, state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= a.patience: break
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db.npz")
    ap.add_argument("--combos", default="joints3d_sam3db_combos.npz"); ap.add_argument("--combos_csv", default="clips_combos.csv")
    ap.add_argument("--weights", type=float, nargs="*", default=[1, 3, 6]); ap.add_argument("--wrong", type=float, default=-2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", default="results/hardneg")
    a = ap.parse_args()

    fmt = guess_format(a.joints)
    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    rows = tr_rows + [r for r in load_combos(a.combos, a.combos_csv) if r["sample"] not in {r["sample"] for r in va_rows}]
    tr, va, te = arrays(rows, fmt), arrays(va_rows, fmt), arrays(test_rows, fmt)
    hard = np.array([judge(r["name"]) <= a.wrong for r in rows]) & (tr[3] == 0)
    jt = np.array([judge(r["name"]) for r in test_rows]); y = te[3]; wrong = jt <= a.wrong
    print(f"train {len(rows)} clips: {int(tr[3].sum())} under-rotated, {int(hard.sum())} ok but went wrong (these get the bigger weight)")
    print(f"test {len(y)} jumps: {int(y.sum())} under-rotated; went wrong {int(wrong.sum())} ({int(y[wrong].sum())} under-rotated, {int((1 - y[wrong]).sum())} ok)", flush=True)

    print(f"\n{'weight':>6s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}   went-wrong jumps only: ROC-AUC | caught | false alarms   all: caught / false alarms")
    res, ens = {}, {}
    for w in a.weights:
        wt = np.where(hard, w, 1).astype(np.float32); P, PV, vals = [], [], []
        for s in range(a.seeds):
            m = train(s, tr, wt, va, a, fmt); PV.append(predict(m, *va[:3])); P.append(predict(m, *te[:3]))
        pv, pt = np.mean(PV, 0), np.mean(P, 0); ens[w] = pt
        flag = pt >= best_threshold(va[3], pv); u = y == 1
        prs = [scores(y, p, 0.5)["pr_auc"] for p in P]
        r = dict(pr_auc=prs, ensemble=scores(y, pt, 0.5)["pr_auc"], roc_auc=float(np.mean([AUC(y, p) for p in P])),
                 val_pr_auc=float(np.mean([scores(va[3], p, 0.5)["pr_auc"] for p in PV])), wrong_roc=float(AUC(y[wrong], pt[wrong])),
                 wrong_roc_seeds=[float(AUC(y[wrong], p[wrong])) for p in P],
                 wrong_caught=int((flag & u & wrong).sum()), wrong_false=int((flag & ~u & wrong).sum()), caught=int((flag & u).sum()), false=int((flag & ~u).sum()))
        res[w] = r
        print(f"{w:6g}{np.mean(prs):10.3f} ± {np.std(prs):.3f}{r['ensemble']:10.3f}{r['roc_auc']:9.3f}{r['val_pr_auc']:8.3f}"
              f"   {r['wrong_roc']:.3f} (seeds {np.mean(r['wrong_roc_seeds']):.3f} ± {np.std(r['wrong_roc_seeds']):.3f}) | {r['wrong_caught']} of {int(y[wrong].sum())} | {r['wrong_false']} of {int((1 - y[wrong]).sum())}"
              f"   {r['caught']} of {int(y.sum())} / {r['false']}", flush=True)
        os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
        pd.DataFrame({"name": [t["name"] for t in test_rows], "under": y.astype(int), "judge": jt, "prob": pt}).to_csv(os.path.join(a.out, "preds", f"weight_{w:g}.csv"), index=False)
    print()
    for w in a.weights[1:]:
        d, ci = boot_diff(y, ens[a.weights[0]], ens[w]); res[w]["diff"], res[w]["ci"] = d, list(ci)
        print(f"ensemble, same test jumps: weight {w:g} vs weight {a.weights[0]:g}: PR-AUC {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/")


if __name__ == "__main__":
    main()
