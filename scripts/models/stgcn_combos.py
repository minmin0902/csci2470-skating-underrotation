"""ST-GCN++ 3D with the two things that helped BiGRU: jump combinations as extra training data, and the 6 foot joints.

The three columns of the README table "Do the two things that worked also work for the other models?", in one job:
  solo          solo jumps only, 17 joints (matched rerun, like the TCN row)
  combos        + jump combinations (loaded as in bigru_combos.py), 17 joints
  combos_feet   + jump combinations, 23 joints: big toe, small toe and heel joined to each ankle in the skeleton graph
Same ST-GCN++ and training as stgcn.py (default settings), same split, seeds 0-4; val and test stay the same solo jumps.
Like bigru_feet.py it also reports, among the test jumps that went wrong (execution score -2 or lower), how well the
model separates under-rotated from fully rotated ones, and how many it catches / false alarms at the val threshold.

python scripts/models/stgcn_combos.py                          # on Oscar: sbatch slurm/stgcn_combos.sh
Results in results/stgcn_combos/. Finished runs are skipped if you run it again.
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score as AUC

import stgcn
from stgcn import STGCNPP, trim, predict, pick_device
from bigru_combos import load_combos, boot_diff
from bigru_feet import arrays, judge, FLIP
from common import load_dataset, val_split, best_threshold, scores

VARIANTS = {"solo": (False, 17), "combos": (True, 17), "combos_feet": (True, 23)}   # (add combinations, joints)
FEET = [(17, 15), (18, 15), (19, 15), (20, 16), (21, 16), (22, 16)]               # toes and heel -> ankle (left, right)


def graph(V):
    """stgcn.coco_graph, with the feet joined to the ankles when V = 23."""
    edges = stgcn.EDGES + (FEET if V == 23 else [])
    def adj(e):
        A = np.zeros((V, V))
        for i, j in e: A[j, i] = 1
        return A / np.maximum(A.sum(0, keepdims=True), 1)
    return np.stack([np.eye(V), adj(edges), adj([(j, i) for i, j in edges])]).astype(np.float32)


class Net(STGCNPP):
    """stgcn.STGCNPP (3D joints as input) for 17 or 23 joints."""
    def __init__(self, V, base=64):
        super().__init__("j", False, base)
        self.V = V
        if V != 17:
            self.data_bn = nn.BatchNorm1d(3 * V)
            for blk in self.blocks:
                blk.gcn.A = nn.Parameter(torch.from_numpy(graph(V)))

    def forward(self, x, mask):
        B, T, _ = x.shape
        x = self.inputs(x.reshape(B, T, self.V, 3), mask)
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(B, self.V * 3, T)).view(B, self.V, 3, T).permute(0, 2, 3, 1)
        m = mask[:, None, :, None]
        x = x * m
        for blk in self.blocks:
            x, m = blk(x, m)
        x = (x * m).sum((2, 3)) / (m.sum((2, 3)) * self.V)
        return self.head(x).squeeze(1)


def mirror(x, V):
    """stgcn.augment for V joints: swap left and right, flip x, for half of the clips."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    if flip.any():
        n = int(flip.sum())
        v = x[flip].view(n, x.shape[1], V, 3)[:, :, FLIP[:V]].clone()
        v[..., 0] *= -1
        x = x.clone(); x[flip] = v.view(n, x.shape[1], -1)
    return x


def run(seed, tr, va, te, a, V):
    """stgcn.run with the default settings, for V joints."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = Net(V, a.base).to(stgcn.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=stgcn.DEV))
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(stgcn.DEV) for t in tr)
    best, best_ep, best_state, wait = -1, 0, None, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        for idx in torch.randperm(len(Xtr)).split(a.bs):
            idx = idx.to(stgcn.DEV)
            x, m = trim(Xtr[idx], Mtr[idx])
            loss = lossf(model(mirror(x, V), m), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        ap = scores(va[2], predict(model, *va[:2]), 0.5)["pr_auc"]
        if ap > best:
            best, best_ep, wait, best_state = ap, ep + 1, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if a.log_epochs:
            print(f"  epoch {ep + 1:2d}  val PR-AUC {ap:.3f}  (best {best:.3f} @ {best_ep})  {time.time() - t0:.0f}s", flush=True)
        if wait >= a.patience: break
    model.load_state_dict(best_state)
    pv, pt = predict(model, *va[:2]), predict(model, *te[:2])
    res = scores(te[2], pt, best_threshold(va[2], pv))
    res.update(epochs=ep + 1, best_epoch=best_ep, val_pr_auc=best)
    return res, pv, pt


def summary(out):
    done = {v: json.load(open(os.path.join(out, f"{v}.json"))) for v in VARIANTS if os.path.exists(os.path.join(out, f"{v}.json"))}
    if not done: return
    print(f"\n{'run':13s}{'clips (under)':>15s}{'test PR-AUC':>16s}{'ensemble':>10s}{'ROC-AUC':>9s}{'val PR':>8s}"
          f"   went wrong: ROC-AUC  caught / false alarms   README cell")
    for v, d in done.items():
        p, w = [r["pr_auc"] for r in d["runs"]], d["went_wrong"]
        wrong = f"{w['roc_auc']:.3f}{w['caught']:>11d} of {w['under']} / {w['false']}" if w else "(no annotations)"
        print(f"{v:13s}{d['clips']:>8d} ({d['under']})  {np.mean(p):.3f} ± {np.std(p):.3f}{d['ensemble']['pr_auc']:10.3f}"
              f"{np.mean([r['roc_auc'] for r in d['runs']]):9.3f}{np.mean([r['val_pr_auc'] for r in d['runs']]):8.3f}"
              f"   {wrong:34s}   {np.mean(p):.3f} ± {np.std(p):.3f} ({d['ensemble']['pr_auc']:.3f})")
    ens = {}
    for v in done:
        df = pd.read_csv(os.path.join(out, "preds", f"{v}.csv")); df = df[(df.split == "test") & (df.seed.astype(str) == "mean")]
        ens[v], y = df.prob.to_numpy(), df.under.to_numpy()
    pairs = []
    for a_, b_ in (("solo", "combos"), ("combos", "combos_feet"), ("solo", "combos_feet")):
        if a_ in ens and b_ in ens:
            d, ci = boot_diff(y, ens[a_], ens[b_])
            pairs.append(dict(base=a_, run=b_, diff=float(d), ci=[float(c) for c in ci]))
            print(f"ensemble, same test jumps: {b_} vs {a_}: PR-AUC {d:+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    json.dump(pairs, open(os.path.join(out, "paired_diffs.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--joints", default="joints3d_sam3db_feet.npz"); ap.add_argument("--combos", default="joints3d_sam3db_combos_feet.npz")
    ap.add_argument("--combos_csv", default="clips_combos.csv")
    ap.add_argument("--same_clips_as", nargs="*", default=["joints_25fps_final.npz", "joints3d_sam3db.npz"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=64, help="channels of the first blocks, as in stgcn.py (smaller only for quick checks)")
    ap.add_argument("--device", default="auto"); ap.add_argument("--log_epochs", action="store_true")
    ap.add_argument("--out", default="results/stgcn_combos")
    a = ap.parse_args()
    stgcn.DEV = pick_device(a.device)
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    todo = [v for v in a.variants if not os.path.exists(os.path.join(a.out, f"{v}.json"))]
    print(f"device {stgcn.DEV}; to run: {', '.join(todo) or 'nothing (all done)'}", flush=True)

    if todo:
        train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
        for f in set(a.same_clips_as):
            other = {r["name"] for r in load_dataset(joints=f)}
            train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
        tr_rows, va_rows = val_split(train_rows)
        val_progs = {r["sample"] for r in va_rows}
        combos = [r for r in load_combos(a.combos, a.combos_csv) if r["sample"] not in val_progs]
        try:
            jt = np.array([judge(r["name"]) for r in test_rows])
        except FileNotFoundError:
            jt = None
            print("dataset/original/annotation not found: the went-wrong numbers are skipped")
        print(f"solo train {len(tr_rows)} / val {len(va_rows)} / test {len(test_rows)} jumps; {len(combos)} combinations", flush=True)

    for v in todo:
        add, V = VARIANTS[v]
        tr, va, te = arrays(tr_rows + (combos if add else []), V), arrays(va_rows, V), arrays(test_rows, V)
        print(f"\n{v}: {len(tr[0])} training clips ({int(tr[2].sum())} under-rotated), {V} joints", flush=True)
        runs, PV, PT = [], [], []
        for s in range(a.seeds):
            t = time.time(); r, pv, pt = run(s, tr, va, te, a, V)
            runs.append(r); PV.append(pv); PT.append(pt)
            print(f"{v} seed {s}: test PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  val PR-AUC {r['val_pr_auc']:.3f}"
                  f"  (best epoch {r['best_epoch']}/{r['epochs']}, {time.time() - t:.0f}s)", flush=True)
        pv, pt, y = np.mean(PV, 0), np.mean(PT, 0), te[2]                 # seed ensemble
        ens = scores(y, pt, best_threshold(va[2], pv)); ens["val_pr_auc"] = scores(va[2], pv, 0.5)["pr_auc"]
        wrong = None
        if jt is not None:                                              # as in bigru_feet.py
            w, u, flag = jt <= -2, y == 1, pt >= best_threshold(va[2], pv)
            wrong = dict(jumps=int(w.sum()), roc_auc=float(AUC(y[w], pt[w])), under=int(u.sum()),
                         caught=int((flag & u).sum()), false=int((flag & ~u).sum()))
        rows = []
        for split, rs, P, yy in (("val", va_rows, PV, va[2]), ("test", test_rows, PT, y)):
            for s, p in list(enumerate(P)) + [("mean", np.mean(P, 0))]:
                rows += [{"name": r["name"], "split": split, "jump": r["jump"], "label": r["label"], "under": int(q),
                          "seed": s, "prob": float(pp)} for r, q, pp in zip(rs, yy, p)]
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "preds", f"{v}.csv"), index=False)
        json.dump({"model": "ST-GCN++", "variant": v, "joints": V, "clips": len(tr[0]), "under": int(tr[2].sum()), "args": vars(a),
                   "runs": runs, "ensemble": ens, "went_wrong": wrong}, open(os.path.join(a.out, f"{v}.json"), "w"), indent=1, default=float)
    summary(a.out)


if __name__ == "__main__":
    main()
