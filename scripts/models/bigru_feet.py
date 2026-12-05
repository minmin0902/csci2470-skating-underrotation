"""Do the feet help? Final model (BiGRU 3D, solo + combinations) with 17 joints against 17 joints + 6 foot joints.

The judges look at where the blade points at the landing, and the 17 joints stop at the ankle.
pack_sam3d_feet.py adds big toe, small toe and heel of each foot from the same SAM 3D Body run (nothing is extracted again).
Both runs go through the same code here (same BiGRU layers as bigru.py, same split, seeds and training loop); the only
difference is whether joints 17-22 are given to the model. We also report how well the model separates under-rotated
from fully rotated jumps among the jumps that went wrong (execution score -2 or lower, see score_vs_goe.py).

  python scripts/models/bigru_feet.py          # -> results/feet/
"""
import argparse, json, os
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import roc_auc_score as AUC

from bigru import DEV
from bigru_combos import load_combos, boot_diff
from common import load_dataset, val_split, best_threshold, scores, normalize, is_under, FORMATS, MAX_T
from dataset import ROOT, joints_path

FLIP = FORMATS["coco3d"]["flip"] + [20, 21, 22, 17, 18, 19]


class Net(nn.Module):                     # the BiGRU of bigru.py, for any number of joints
    def __init__(self, c_in, hidden=64, layers=2, drop=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(c_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden, 1))

    def forward(self, x, mask):
        h = self.inp(x); lengths = mask.sum(1).long().clamp(min=1).cpu(); T = int(lengths.max())
        out, _ = self.gru(pack_padded_sequence(h[:, :T], lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T); m = mask[:, :T, None]
        return self.head(torch.cat([(out * m).sum(1) / m.sum(1).clamp(min=1), out.masked_fill(m == 0, -1e9).max(1).values], 1))[:, 0]


def arrays(rows, joints, max_t=MAX_T):
    X = np.zeros((len(rows), max_t, joints, 3), np.float32); M = np.zeros((len(rows), max_t), np.float32)
    for i, r in enumerate(rows):
        k = normalize(r["kpts"], "coco3d")[:max_t, :joints]; X[i, :len(k)] = k; M[i, :len(k)] = 1
    return X.reshape(len(rows), max_t, -1), M, np.array([is_under(r["label"]) for r in rows], np.float32)


def mirror(x, joints):
    """swap left and right joints and flip x for half of the clips (under-rotation doesn't depend on spin direction)"""
    f = torch.rand(x.shape[0], device=x.device) < 0.5
    if f.any():
        v = x[f].view(int(f.sum()), x.shape[1], joints, 3)[:, :, list(FLIP[:joints])].clone(); v[..., 0] = -v[..., 0]
        x = x.clone(); x[f] = v.reshape(v.shape[0], x.shape[1], -1)
    return x


@torch.no_grad()
def predict(model, X, M, bs=256):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).to(DEV), torch.from_numpy(M[i:i + bs]).to(DEV))).cpu().numpy() for i in range(0, len(X), bs)])


def train(seed, tr, va, a, joints):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Net(tr[0].shape[-1], a.hidden, a.layers, a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=DEV))
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(DEV) for t in tr); best, state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            loss = lossf(model(mirror(Xtr[idx], joints), Mtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
        ap = scores(va[2], predict(model, *va[:2]), 0.5)["pr_auc"]
        if ap > best: best, state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= a.patience: break
    model.load_state_dict(state)
    return model


_ann = {}
def judge(name):                         # mean execution score of the 9 judges, name = s<program>_<element>
    prog, el = name[1:].split("_")
    if prog not in _ann: _ann[prog] = json.load(open(os.path.join(ROOT, "..", "original", "annotation", prog + ".json")))["executed_element"]
    return float(np.mean(_ann[prog][el]["judge_score"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="joints3d_sam3db_feet.npz")
    ap.add_argument("--combos", default="joints3d_sam3db_combos_feet.npz"); ap.add_argument("--combos_csv", default="clips_combos.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--variants", type=int, nargs="*", default=[17, 23], help="how many joints to give the model (70 needs the --all files)")
    ap.add_argument("--out", default="results/feet")
    a = ap.parse_args()
    global FLIP
    z = np.load(joints_path(a.joints))
    if "flip" in z: FLIP = z["flip"]                     # the --all files bring their own left<->right table

    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    rows = tr_rows + [r for r in load_combos(a.combos, a.combos_csv) if r["sample"] not in {r["sample"] for r in va_rows}]
    jt = np.array([judge(r["name"]) for r in test_rows]); wrong = jt <= -2
    print(f"train {len(rows)} clips (solo + combinations) / val {len(va_rows)} / test {len(test_rows)}; {rows[0]['kpts'].shape[1]} joints in the file", flush=True)
    print(f"\n{'input':22s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}   went-wrong jumps only: ROC-AUC   caught / false alarms")
    res, ens = {}, {}; os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    NAMES = {17: "17 joints", 23: "17 joints + feet", 70: "all 70 joints"}
    for J in a.variants:
        name = NAMES.get(J, f"{J} joints")
        tr, va, te = arrays(rows, J), arrays(va_rows, J), arrays(test_rows, J); y = te[2]; P, PV = [], []
        for s in range(a.seeds):
            m = train(s, tr, va, a, J); PV.append(predict(m, *va[:2])); P.append(predict(m, *te[:2]))
        pv, pt = np.mean(PV, 0), np.mean(P, 0); ens[name] = pt; flag = pt >= best_threshold(va[2], pv); u = y == 1
        prs = [scores(y, p, 0.5)["pr_auc"] for p in P]; wr = [float(AUC(y[wrong], p[wrong])) for p in P]
        res[name] = dict(pr_auc=prs, ensemble=scores(y, pt, 0.5)["pr_auc"], roc_auc=float(np.mean([AUC(y, p) for p in P])),
                         val_pr_auc=float(np.mean([scores(va[2], p, 0.5)["pr_auc"] for p in PV])), wrong_roc=float(AUC(y[wrong], pt[wrong])),
                         wrong_roc_seeds=wr, caught=int((flag & u).sum()), false=int((flag & ~u).sum()))
        r = res[name]
        print(f"{name:22s}{np.mean(prs):10.3f} ± {np.std(prs):.3f}{r['ensemble']:10.3f}{r['roc_auc']:9.3f}{r['val_pr_auc']:8.3f}"
              f"   {r['wrong_roc']:.3f} (seeds {np.mean(wr):.3f} ± {np.std(wr):.3f})   {r['caught']} of {int(u.sum())} / {r['false']}", flush=True)
        pd.DataFrame({"name": [t["name"] for t in test_rows], "under": y.astype(int), "judge": jt, "prob": pt}).to_csv(
            os.path.join(a.out, "preds", name.replace(" ", "_").replace("+", "plus") + ".csv"), index=False)
    print(); names = list(ens)
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            d, ci = boot_diff(y, ens[n1], ens[n2]); res[f"{n2} vs {n1}"] = dict(diff=d, ci=list(ci))
            print(f"ensemble, same test jumps: {n2} vs {n1}: PR-AUC {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/")


if __name__ == "__main__":
    main()
