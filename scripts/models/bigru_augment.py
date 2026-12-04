"""BiGRU with more augmentation: does a small time stretch or rotation help?

Same model, data, split, seeds and training loop as bigru.py (settings from results/bigru/chosen.json); only the
augmentation changes. On top of the mirror flip:
  --speed 0.1   each clip plays up to 10% faster or slower
  --rot 10      each clip is turned by up to 10 degrees (2D: in the image plane, 3D: around the vertical axis)
Runs none (mirror only), speed, rot and both on 2D and 3D, 5 seeds each; the best on val is the one to use.
With none, the numbers are exactly those of bigru.py.

python scripts/models/bigru_augment.py          # on Oscar: sbatch slurm/bigru_augment.sh
Results in results/bigru_augment/. Run it again after a stop: finished variants are skipped.
"""
import argparse, csv, json, math, os, statistics, time
from argparse import Namespace
import numpy as np
import torch, torch.nn as nn

from common import load_dataset, val_split, best_threshold, scores, FORMATS, guess_format
from tcn_plus import build
from bigru import BiGRU, DEV, augment as mirror, predict

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
INPUTS = {"2d": "joints_25fps_final.npz", "3d": "joints3d_sam3db.npz"}
VARIANTS = ["none", "speed", "rot", "both"]
AXES = {"coco2d": (0, 1), "coco3d": (0, 2)}  # the two coordinates a rotation mixes: 2D x, y; 3D x, z (y is vertical)


def stretch(x, m, speed):
    """Play each clip up to ±speed faster or slower. Its real frames are resampled to the new length, so the mask
    changes too (capped at the padded length)."""
    B, T, C = x.shape
    L = m.sum(1)  # real length of each clip
    L2 = (L * (1 + (torch.rand(B, device=x.device) * 2 - 1) * speed)).round().clamp(2, T)  # new length
    j = torch.arange(T, device=x.device, dtype=x.dtype)[None]  # frame index in the new clip
    src = torch.minimum(j * (L - 1)[:, None] / (L2 - 1)[:, None], (L - 1)[:, None])  # where it falls in the old clip
    i0 = src.floor().long()
    i1 = torch.minimum(i0 + 1, (L - 1).long()[:, None])
    w = (src - i0)[..., None]
    take = lambda i: x.gather(1, i[..., None].expand(-1, -1, C))  # noqa: E731
    m2 = (j < L2[:, None]).to(x.dtype)
    return (take(i0) * (1 - w) + take(i1) * w) * m2[..., None], m2


def rotate(x, fmts, deg):
    """Turn each clip's skeleton by a random angle in ±deg degrees, the same for all its frames."""
    B, T, _ = x.shape
    a = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(deg)
    c, s = a.cos()[:, None, None], a.sin()[:, None, None]
    v = x.reshape(B, T, len(fmts), 17, 3).clone()
    for p, f in enumerate(fmts):
        i, k = AXES[f]
        u, w = v[:, :, p, :, i].clone(), v[:, :, p, :, k].clone()
        v[:, :, p, :, i], v[:, :, p, :, k] = c * u - s * w, s * u + c * w
    return v.reshape(B, T, -1)


def augment(x, m, flips, fmts, speed, rot):
    """bigru.py's mirror (same random numbers), then the time stretch and the rotation if they are on."""
    x = mirror(x, flips)
    if speed > 0:
        x, m = stretch(x, m, speed)
    if rot > 0:
        x = rotate(x, fmts, rot)
    return x, m


def run(seed, tr, va, te, a, fmts):
    """bigru.run for the binary target, with augment() above in place of the mirror alone."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = BiGRU(fmts, a.vel, a.angles, 0, a.hidden, a.layers, a.drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    pos_w = torch.tensor((1 - tr[3].mean()) / tr[3].mean(), device=DEV)  # ~6: under-rotated jumps are rare
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, Mtr, Ztr, ytr = (torch.from_numpy(t).to(DEV) for t in tr)
    flips = [FORMATS[f]["flip"] for f in fmts]
    best, best_ep, best_state, wait = -1, 0, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=DEV).split(a.bs):
            x, m = augment(Xtr[idx], Mtr[idx], flips, fmts, a.speed, a.rot)
            loss = lossf(model(x, m, Ztr[idx])[:, 0], ytr[idx])
            opt.zero_grad(); loss.backward()
            if a.clip > 0: nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
        ap = scores(va[3], predict(model, *va[:3]), 0.5)["pr_auc"]
        if ap > best:
            best, best_ep, best_state, wait = ap, ep + 1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        if a.log_epochs:
            print(f"  seed {seed} epoch {ep + 1}: val pr_auc {ap:.3f}, best {best:.3f} @ {best_ep}", flush=True)
        if wait >= a.patience: break
    model.load_state_dict(best_state)
    pv, pt = predict(model, *va[:3]), predict(model, *te[:3])
    res = {**scores(te[3], pt, best_threshold(va[3], pv)), "val_pr_auc": best, "epochs": ep + 1, "best_epoch": best_ep}
    return res, pv, pt


def load(ik):
    """Same clips, split and arrays as bigru.py --same_clips_as both files (train 2063 / val 238 / test 555)."""
    f = INPUTS[ik]; fmt = guess_format(f)
    tr_rows, te_rows = load_dataset("train", joints=f), load_dataset("test", joints=f)
    for g in INPUTS.values():
        names = {r["name"] for r in load_dataset(joints=g)}
        tr_rows = [r for r in tr_rows if r["name"] in names]; te_rows = [r for r in te_rows if r["name"] in names]
    tr_rows, va_rows = val_split(tr_rows)
    tr, va, te = ((x, m, z[:, :0], y) for x, m, z, y in (build(r, [f], [fmt], {}) for r in (tr_rows, va_rows, te_rows)))
    info = {s: [(r["name"], r["jump"], r["label"]) for r in rows] for s, rows in (("val", va_rows), ("test", te_rows))}
    return (tr, va, te, [fmt]), info


def arch(extra):
    """bigru.py's defaults with the settings picked on val (results/bigru/chosen.json) on top."""
    p = argparse.ArgumentParser(prog="chosen.json")
    p.add_argument("--hidden", type=int, default=64); p.add_argument("--layers", type=int, default=2)
    p.add_argument("--drop", type=float, default=0.2); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3); p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--vel", action="store_true"); p.add_argument("--angles", action="store_true")
    return vars(p.parse_args(extra))


DATA = {}  # input -> (tr, va, te, fmts), filled in every worker


def _init(data, threads):
    DATA.update(data)
    if threads: torch.set_num_threads(threads)


def _job(task):
    ik, vk, seed, a = task
    tr, va, te, fmts = DATA[ik]
    t = time.time()
    return (ik, vk, seed, *run(seed, tr, va, te, a, fmts), time.time() - t)


def save(out, ik, vk, a, done, data, info):
    """Write <input>_<variant>.json and preds/<input>_<variant>.csv once all seeds of a variant are done."""
    seeds = sorted(done)
    runs, PV, PT = [done[s][0] for s in seeds], [done[s][1] for s in seeds], [done[s][2] for s in seeds]
    yv, yt = data[1][3], data[2][3]
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)
    ens = {**scores(yt, pt, best_threshold(yv, pv)), "val_pr_auc": scores(yv, pv, 0.5)["pr_auc"]}
    with open(os.path.join(out, f"{ik}_{vk}.json"), "w") as f:
        json.dump({"input": ik, "variant": vk, "joints": INPUTS[ik], "seeds": seeds, "args": vars(a), "runs": runs,
                   "ensemble": ens}, f, indent=1, default=float)
    rows = []
    for split, P, y in (("val", PV, yv), ("test", PT, yt)):
        for s, p in list(zip(seeds, P)) + [("mean", np.mean(P, 0))]:
            rows += [{"name": n, "split": split, "jump": j, "label": lab, "under": int(yy), "seed": s, "prob": float(pp)}
                     for (n, j, lab), yy, pp in zip(info[split], y, p)]
    os.makedirs(os.path.join(out, "preds"), exist_ok=True)
    with open(os.path.join(out, "preds", f"{ik}_{vk}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def summary(out):
    from scipy.stats import ttest_ind
    rows = []
    for ik in INPUTS:
        part, base = [], None
        for vk in VARIANTS:
            p = os.path.join(out, f"{ik}_{vk}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            col = lambda k: [r[k] for r in d["runs"]]  # noqa: E731
            r = {"input": ik, "variant": vk, "speed": d["args"]["speed"], "rot": d["args"]["rot"],
                 "val_pr_auc": statistics.mean(col("val_pr_auc")), "val_std": statistics.pstdev(col("val_pr_auc")),
                 "test_pr_auc": statistics.mean(col("pr_auc")), "test_std": statistics.pstdev(col("pr_auc")),
                 "ensemble": d["ensemble"]["pr_auc"], "roc_auc": statistics.mean(col("roc_auc")),
                 "f1": statistics.mean(col("f1")), "per_seed": " ".join(f"{x:.3f}" for x in col("pr_auc"))}
            if vk == "none":
                base = col("pr_auc")
            elif base and len(base) > 1 and len(col("pr_auc")) > 1:
                r["diff_vs_none"] = r["test_pr_auc"] - statistics.mean(base)
                r["welch_p"] = float(ttest_ind(col("pr_auc"), base, equal_var=False).pvalue)
            part.append(r)
        if part:
            max(part, key=lambda r: r["val_pr_auc"])["chosen_on_val"] = True
        rows += part
    if not rows:
        return
    print("\ntest set (mean ± std over seeds); the variant with the best val PR-AUC is marked *")
    print(f"{'':12s}{'speed':>6s}{'rot':>5s}{'val PR-AUC':>15s}{'test PR-AUC':>15s}{'ens':>7s}{'ROC':>7s}{'F1':>6s}{'vs none':>16s}")
    for r in rows:
        diff = f"{r['diff_vs_none']:+.3f} p={r['welch_p']:.2f}" if "diff_vs_none" in r else ""
        print(f"{r['input'] + ' ' + r['variant'] + (' *' if r.get('chosen_on_val') else ''):12s}{r['speed']:6g}{r['rot']:5g}"
              f"{r['val_pr_auc']:9.3f}±{r['val_std']:.3f}{r['test_pr_auc']:9.3f}±{r['test_std']:.3f}"
              f"{r['ensemble']:7.3f}{r['roc_auc']:7.3f}{r['f1']:6.2f}{diff:>16s}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"saved -> {os.path.join(out, 'summary.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=list(INPUTS), choices=list(INPUTS))
    ap.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--speed", type=float, default=0.1, help="time stretch of the speed / both variants (0.1 = ±10%%)")
    ap.add_argument("--rot", type=float, default=10.0, help="rotation of the rot / both variants, in degrees")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    ap.add_argument("--workers", type=int, default=min(10, cpus), help="seeds trained at once in separate processes (also on one GPU)")
    ap.add_argument("--log_epochs", action="store_true", help="print val PR-AUC after every epoch (easiest to read with --workers 1)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bigru_augment"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(ROOT, "results", "bigru", "chosen.json")) as f:
        chosen = {ik: v["args"] for ik, v in json.load(f).items()}
    amount = {"none": (0.0, 0.0), "speed": (a.speed, 0.0), "rot": (0.0, a.rot), "both": (a.speed, a.rot)}
    todo = [(ik, vk) for ik in a.inputs for vk in a.variants if not os.path.exists(os.path.join(a.out, f"{ik}_{vk}.json"))]
    print(f"device {DEV}; to run: {', '.join(f'{ik} {vk}' for ik, vk in todo) or 'nothing (all done)'}", flush=True)

    data, info, settings, tasks = {}, {}, {}, []
    for ik in dict.fromkeys(ik for ik, _ in todo):
        data[ik], info[ik] = load(ik)
        tr, va, te, fmts = data[ik]
        print(f"{ik}: {INPUTS[ik]} ({fmts[0]}), chosen settings {' '.join(chosen[ik]) or '(base)'}; train {len(tr[3])} / "
              f"val {len(va[3])} / test {len(te[3])} jumps, under-rotated {tr[3].mean():.1%} / {va[3].mean():.1%} / "
              f"{te[3].mean():.1%}", flush=True)
    for ik, vk in todo:
        speed, rot = amount[vk]
        settings[ik, vk] = Namespace(**arch(chosen[ik]), speed=speed, rot=rot, epochs=a.epochs, patience=a.patience,
                                     bs=a.bs, log_epochs=a.log_epochs)
        tasks += [(ik, vk, s, settings[ik, vk]) for s in range(a.seeds)]

    done, t0 = {key: {} for key in todo}, time.time()

    def collect(out):
        ik, vk, s, r, pv, pt, secs = out
        done[ik, vk][s] = (r, pv, pt)
        print(f"{ik} {vk:5s} seed {s}: test pr_auc {r['pr_auc']:.3f} roc {r['roc_auc']:.3f} f1 {r['f1']:.3f}  "
              f"val pr_auc {r['val_pr_auc']:.3f} (best epoch {r['best_epoch']}/{r['epochs']}, {secs:.0f}s; "
              f"{time.time() - t0:.0f}s so far)", flush=True)
        if len(done[ik, vk]) == a.seeds:
            save(a.out, ik, vk, settings[ik, vk], done[ik, vk], data[ik], info[ik])

    if tasks and a.workers > 1:  # seeds in separate processes, one CPU thread each; they share the GPU
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(tasks)), initializer=_init, initargs=(data, 1)) as pool:
            for out in pool.imap_unordered(_job, tasks):
                collect(out)
    else:
        _init(data, 0)
        for task in tasks:
            collect(_job(task))
    summary(a.out)


if __name__ == "__main__":
    main()
