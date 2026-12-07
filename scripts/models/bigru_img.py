"""Does the picture of the landing help? BiGRU on joints against BiGRU on joints + image features.

The joints do not show the blade on the ice. extract_img_landing.py runs a pretrained ResNet-50 on the skater crops
of the 25 landing frames (whole skater / legs). Here we shrink those features (PCA, fitted on the training clips)
and give them to the same BiGRU, on the frames where we have them (zeros + a 0/1 flag elsewhere).

Only solo jumps are used for training (we have no image features for the jump combinations), so compare the rows
of this table with each other, not with the final model.

  python scripts/models/bigru_img.py          # -> results/img/
"""
import argparse, json, os
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score as AUC

from bigru import DEV
from bigru_combos import boot_diff
from bigru_feet import Net, predict, judge, FLIP
from common import load_dataset, val_split, best_threshold, scores, normalize, is_under, MAX_T

J = 23


def joint_arrays(rows):
    X = np.zeros((len(rows), MAX_T, J * 3), np.float32); M = np.zeros((len(rows), MAX_T), np.float32)
    for i, r in enumerate(rows):
        k = normalize(r["kpts"], "coco3d")[:MAX_T, :J]; X[i, :len(k)] = k.reshape(len(k), -1); M[i, :len(k)] = 1
    return X, M, np.array([is_under(r["label"]) for r in rows], np.float32)


def image_arrays(rows, img, crop, pca, sd):
    """(clips, MAX_T, dims + 1): image features on the landing frames, last channel = 1 where we have them"""
    F = np.zeros((len(rows), MAX_T, pca.n_components_ + 1), np.float32)
    for i, r in enumerate(rows):
        k = img["idx"].get(r["name"])
        if k is None: continue
        n, s = int(img["length"][k]), int(img["start"][k]); n = min(n, MAX_T - s)
        if n <= 0: continue
        F[i, s:s + n, :-1] = pca.transform(img["feats"][k, :n, crop].astype(np.float32)) / sd; F[i, s:s + n, -1] = 1
    return F


def mirror(x):
    """swap left and right joints and flip x for half of the clips; the image channels stay as they are"""
    f = torch.rand(x.shape[0], device=x.device) < 0.5
    if f.any():
        v = x[f][:, :, :J * 3].reshape(int(f.sum()), x.shape[1], J, 3)[:, :, list(FLIP[:J])].clone(); v[..., 0] = -v[..., 0]
        x = x.clone(); x[f, :, :J * 3] = v.reshape(v.shape[0], x.shape[1], -1)
    return x


def train(seed, tr, va, a, flip):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Net(tr[0].shape[-1], a.hidden, a.layers, a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=DEV))
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(DEV) for t in tr); best, state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            xb = mirror(Xtr[idx]) if flip else Xtr[idx]
            loss = lossf(model(xb, Mtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
        ap = scores(va[2], predict(model, *va[:2]), 0.5)["pr_auc"]
        if ap > best: best, state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= a.patience: break
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db_feet.npz")
    ap.add_argument("--img", default=os.path.expanduser("~/skate/data/img_land25.npz"))
    ap.add_argument("--dims", type=int, default=32, help="image feature size after PCA")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--out", default="results/img")
    a = ap.parse_args()

    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    z = np.load(a.img); img = dict(feats=z["feats"], length=z["length"], start=z["start"], idx={n: i for i, n in enumerate(z["names"])})
    have = lambda rows: np.mean([r["name"] in img["idx"] and img["length"][img["idx"][r["name"]]] > 0 for r in rows])
    jt = np.array([judge(r["name"]) for r in test_rows]); wrong = jt <= -2
    print(f"train {len(tr_rows)} solo jumps / val {len(va_rows)} / test {len(test_rows)}; "
          f"clips with image features: train {have(tr_rows):.0%}, val {have(va_rows):.0%}, test {have(test_rows):.0%}", flush=True)

    jo = {k: joint_arrays(r) for k, r in [("tr", tr_rows), ("va", va_rows), ("te", test_rows)]}
    y = jo["te"][2]; im = {}
    for c, cname in [(0, "whole skater"), (1, "legs")]:
        ks = [img["idx"][r["name"]] for r in tr_rows if r["name"] in img["idx"]]
        fit = np.concatenate([img["feats"][k, :img["length"][k], c] for k in ks]).astype(np.float32)
        pca = PCA(a.dims, random_state=0).fit(fit); sd = float(pca.transform(fit[:20000]).std())
        print(f"image features, {cname}: {a.dims} PCA dims keep {pca.explained_variance_ratio_.sum():.0%} of the variance", flush=True)
        im[cname] = {k: image_arrays(r, img, c, pca, sd) for k, r in [("tr", tr_rows), ("va", va_rows), ("te", test_rows)]}

    def data(joints, crop):
        out = {}
        for k in ("tr", "va", "te"):
            parts = ([jo[k][0]] if joints else []) + ([im[crop][k]] if crop else [])
            out[k] = (np.concatenate(parts, -1), jo[k][1], jo[k][2])
        return out

    variants = [("joints (17 + feet)", True, None), ("joints + image, whole skater", True, "whole skater"),
                ("joints + image, legs", True, "legs"), ("image only, legs", False, "legs")]
    print(f"\n{'input':30s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}   went-wrong jumps only: ROC-AUC   caught / false alarms")
    res, ens = {}, {}; os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    for name, joints, crop in variants:
        d = data(joints, crop); tr, va, te = d["tr"], d["va"], d["te"]; P, PV = [], []
        for s in range(a.seeds):
            m = train(s, tr, va, a, flip=joints); PV.append(predict(m, *va[:2])); P.append(predict(m, *te[:2]))
        pv, pt = np.mean(PV, 0), np.mean(P, 0); ens[name] = pt; flag = pt >= best_threshold(va[2], pv); u = y == 1
        prs = [scores(y, p, 0.5)["pr_auc"] for p in P]; wr = [float(AUC(y[wrong], p[wrong])) for p in P]
        r = res[name] = dict(pr_auc=prs, ensemble=scores(y, pt, 0.5)["pr_auc"], roc_auc=float(np.mean([AUC(y, p) for p in P])),
                             val_pr_auc=float(np.mean([scores(va[2], p, 0.5)["pr_auc"] for p in PV])), wrong_roc=float(AUC(y[wrong], pt[wrong])),
                             wrong_roc_seeds=wr, caught=int((flag & u).sum()), false=int((flag & ~u).sum()))
        print(f"{name:30s}{np.mean(prs):10.3f} ± {np.std(prs):.3f}{r['ensemble']:10.3f}{r['roc_auc']:9.3f}{r['val_pr_auc']:8.3f}"
              f"   {r['wrong_roc']:.3f} (seeds {np.mean(wr):.3f} ± {np.std(wr):.3f})   {r['caught']} of {int(u.sum())} / {r['false']}", flush=True)
        pd.DataFrame({"name": [t["name"] for t in test_rows], "under": y.astype(int), "judge": jt, "prob": pt}).to_csv(
            os.path.join(a.out, "preds", name.replace(" ", "_").replace("+", "plus").replace(",", "").replace("(", "").replace(")", "") + ".csv"), index=False)
    print(); base = variants[0][0]
    for name, _, _ in variants[1:]:
        d, ci = boot_diff(y, ens[base], ens[name]); res[f"{name} vs {base}"] = dict(diff=d, ci=list(ci))
        print(f"ensemble, same test jumps: {name} vs {base}: PR-AUC {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    print(f"always ok {y.mean():.3f}; went-wrong jumps {int(wrong.sum())} ({int(y[wrong].sum())} under)")
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/")


if __name__ == "__main__":
    main()
