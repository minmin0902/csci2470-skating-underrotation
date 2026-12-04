"""Which part of the jump does the model look at? Hide one part of every test clip and see how the scores change.

The final model (BiGRU 3D, solo + combinations, 5 seeds) is trained once. Then, without training again:
  1. find the flight in every test clip (the frame where the body turns fastest, same detector as split_combos.py)
  2. hide one part at a time: the frames are replaced by the last frame before the part (the skater "freezes"),
     so the model gets no motion from that part
        before | take-off (12 frames before the flight) | flight (13 frames) | landing (12 frames after) | after
  3. also the other way round: show ONLY one part and nothing else
  4. slide a 9-frame hidden window over the clip to draw a curve (frames relative to the middle of the flight)
If hiding the landing hurts most, the model decides from the landing.

  python scripts/models/where_looks.py          # -> results/where_looks/results.json
"""
import argparse, json, os, sys
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from bigru import BiGRU, DEV, augment, predict
from bigru_combos import load_combos, arrays
from common import load_dataset, val_split, scores, guess_format, FORMATS
from split_combos import find_jumps
from sklearn.metrics import average_precision_score as AP

PARTS = {"before": (None, -18), "take-off": (-18, -6), "flight": (-6, 7), "landing": (7, 19), "after": (19, None)}


def train(seed, tr, va, a, fmt):
    torch.manual_seed(seed); np.random.seed(seed)
    model = BiGRU([fmt], False, False, 0, a.hidden, a.layers, a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - tr[3].mean()) / tr[3].mean(), device=DEV))
    Xtr, Mtr, Ztr, ytr = (torch.from_numpy(t).to(DEV) for t in tr)
    flips = [FORMATS[fmt]["flip"]]; best, state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            loss = lossf(model(augment(Xtr[idx], flips), Mtr[idx], Ztr[idx])[:, 0], ytr[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
        ap = scores(va[3], predict(model, *va[:3]), 0.5)["pr_auc"]
        if ap > best: best, state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= a.patience: break
    model.load_state_dict(state); model.eval()
    return model


def span(p, T, lo, hi):
    return max(0, 0 if lo is None else p + lo), min(T, T if hi is None else p + hi)


def hide(rows, peaks, lo, hi):
    out = []
    for r, p in zip(rows, peaks):
        k = r["kpts"].copy(); s, e = span(p, len(k), lo, hi)
        if e > s: k[s:e] = k[s - 1] if s > 0 else k[min(e, len(k) - 1)]
        out.append(dict(r, kpts=k))
    return out


def only(rows, peaks, lo, hi):
    out = []
    for r, p in zip(rows, peaks):
        s, e = span(p, len(r["kpts"]), lo, hi)
        out.append(dict(r, kpts=r["kpts"][s:e] if e - s >= 2 else r["kpts"][:2]))
    return out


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
    ap.add_argument("--out", default="results/where_looks")
    a = ap.parse_args()

    fmt = guess_format(a.joints)
    train_rows, test_rows = load_dataset("train", joints=a.joints), load_dataset("test", joints=a.joints)
    for f in set(a.same_clips_as):
        other = {r["name"] for r in load_dataset(joints=f)}
        train_rows = [r for r in train_rows if r["name"] in other]; test_rows = [r for r in test_rows if r["name"] in other]
    tr_rows, va_rows = val_split(train_rows)
    combos = [r for r in load_combos(a.combos, a.combos_csv) if r["sample"] not in {r["sample"] for r in va_rows}]
    tr, va = arrays(tr_rows + combos, fmt), arrays(va_rows, fmt)
    models = [train(s, tr, va, a, fmt) for s in range(a.seeds)]
    print(f"trained {len(models)} models on {len(tr[0])} clips (solo + combinations)", flush=True)

    peaks = [find_jumps(r["kpts"], 1)[0][0] for r in test_rows]
    y = arrays(test_rows, fmt)[3]; u = y.astype(bool)
    score = lambda rows: np.mean([predict(m, *arrays(rows, fmt)[:3]) for m in models], 0)
    base = score(test_rows); res = {"peaks": peaks, "parts": {}, "only": {}, "curve": {}}
    print(f"test: {len(y)} jumps, {int(u.sum())} under-rotated. flight found at frame {np.median(peaks):.0f} of {np.median([len(r['kpts']) for r in test_rows]):.0f} (median)")
    print(f"\n{'hidden part':14s}{'PR-AUC':>8s}{'change':>8s}   mean score: under-rotated / ok")
    print(f"{'nothing':14s}{AP(y, base):8.3f}{'':8s}   {base[u].mean():.3f} / {base[~u].mean():.3f}")
    for name, (lo, hi) in PARTS.items():
        p = score(hide(test_rows, peaks, lo, hi))
        res["parts"][name] = dict(pr_auc=AP(y, p), under=float(p[u].mean()), ok=float(p[~u].mean()))
        print(f"{name:14s}{AP(y, p):8.3f}{AP(y, p) - AP(y, base):+8.3f}   {p[u].mean():.3f} / {p[~u].mean():.3f}", flush=True)
    print(f"\n{'only this part':14s}{'PR-AUC':>8s}   (always-ok baseline {u.mean():.3f}, whole clip {AP(y, base):.3f})")
    for name, (lo, hi) in list(PARTS.items()) + [("take-off+flight", (-18, 7)), ("flight+landing", (-6, 19)), ("all three", (-18, 19))]:
        p = score(only(test_rows, peaks, lo, hi)); res["only"][name] = AP(y, p)
        print(f"{name:14s}{AP(y, p):8.3f}", flush=True)
    print("\nsliding hidden window (9 frames), centre in frames from the middle of the flight -> PR-AUC")
    for c in range(-36, 49, 4):
        p = score(hide(test_rows, peaks, c - 4, c + 5)); res["curve"][c] = dict(pr_auc=AP(y, p), under=float(p[u].mean()), ok=float(p[~u].mean()))
    print("  " + "  ".join(f"{c:+d}:{v['pr_auc']:.3f}" for c, v in res["curve"].items()))
    res["base"] = dict(pr_auc=AP(y, base), under=float(base[u].mean()), ok=float(base[~u].mean()))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print(f"saved -> {a.out}/results.json")


if __name__ == "__main__":
    main()
