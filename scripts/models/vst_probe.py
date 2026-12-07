"""Quick check: do the FineFS video features (Video Swin Transformer, 185 x 1024 per program) help?

The joints do not show the blade on the ice; the video might. FineFS gives one feature file per program:
185 vectors spread evenly over the whole video, so one vector covers about 1 s. For each solo jump we take
the vectors that cover the jump, train a simple classifier on them (the video network itself is not trained),
and also mix its score with the score of the joints model (BiGRU, 17 joints + feet).

  python scripts/models/vst_probe.py
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
OURS = os.path.join(REPO, "dataset", "ours")


def durations(video_dir, cache):
    """Length of every program video in seconds (read once, then cached)."""
    if os.path.exists(cache): return json.load(open(cache))
    import cv2
    d = {}
    for f in sorted(os.listdir(video_dir)):
        if not f.endswith(".mp4"): continue
        c = cv2.VideoCapture(os.path.join(video_dir, f))
        n, fps = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS) or 25.0
        c.release()
        if n > 0: d[f[:-4]] = n / fps
    json.dump(d, open(cache, "w"))
    return d


def jump_vectors(feat, dur, t0, t1):
    """Vectors of one jump: mean over the jump, the last one (landing), and the one after it."""
    n = len(feat)
    pos = lambda t: int(np.clip(t / dur * n, 0, n - 1))
    a, b = pos(t0), pos(t1)
    seg = feat[a:b + 1]
    return np.concatenate([seg.mean(0), feat[b], feat[min(b + 1, n - 1)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=os.path.join(REPO, "dataset", "original", "video_features", "video_features"))
    ap.add_argument("--video", default=os.path.expanduser("~/skate/FineFS/video"))
    ap.add_argument("--joints_preds", default=os.path.join(REPO, "results", "all70", "preds", "17_joints_plus_feet.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "vst_probe"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dur = durations(a.video, os.path.join(a.out, "durations.json"))
    clips = pd.read_csv(os.path.join(OURS, "clips.csv"), keep_default_na=False)
    clips = clips[clips.invalid == 0]
    jp = pd.read_csv(a.joints_preds)                       # the same 555 test jumps as every other table
    keep_test = set(jp.name)

    X, rows, cache = [], [], {}
    for r in clips.to_dict("records"):
        s = str(r["sample"])
        if s not in dur or (r["split"] == "test" and r["name"] not in keep_test): continue
        if s not in cache:
            p = os.path.join(a.feat, f"{s}.pkl")
            if not os.path.exists(p): continue
            cache[s] = torch.load(p, map_location="cpu", weights_only=False).float().numpy()
        t0, t1 = r["start"] + r["pad"], r["end"] - r["pad"]   # the jump itself, without the 1 s added around it
        X.append(jump_vectors(cache[s], dur[s], t0, t1)); rows.append(r)
    X = np.stack(X); d = pd.DataFrame(rows); y = (d.label != "ok").astype(int).values
    sys.path.insert(0, HERE)
    from common import val_split                             # same validation programs as the other models
    val_progs = {r["sample"] for r in val_split([r for r in rows if r["split"] == "train"])[1]}
    d.loc[(d.split == "train") & d["sample"].isin(val_progs), "split"] = "val"
    tr, va, te = (d.split == "train").values, (d.split == "val").values, (d.split == "test").values
    secs = np.median([dur[str(s)] for s in d["sample"].unique()]) / 185
    print(f"train {tr.sum()} ({y[tr].sum()} under) / val {va.sum()} / test {te.sum()} ({y[te].sum()} under); "
          f"one video vector covers about {secs:.1f} s")

    sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
    best = None
    for C in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:           # strong regularisation: 3072 numbers, 2063 jumps
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xs[tr], y[tr])
        v = AP(y[va], m.predict_proba(Xs[va])[:, 1])
        print(f"  C={C:<7g} val PR-AUC {v:.3f}")
        if best is None or v > best[0]: best = (v, C, m)
    _, C, m = best
    pv = m.predict_proba(Xs[te])[:, 1]

    t = d[te].reset_index(drop=True).merge(jp[["name", "judge", "prob"]], on="name", how="left")
    yt, pj = y[te], t.prob.values
    wrong = (t.judge <= -2).values
    mix = rankdata(pv) + rankdata(pj)                        # simple average of the two rankings
    rng = np.random.default_rng(0); diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].sum() == 0: continue
        diffs.append(AP(yt[i], mix[i]) - AP(yt[i], pj[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    print(f"\n{'input':34s}{'test PR-AUC':>12s}{'ROC-AUC':>9s}{'went-wrong jumps only: ROC-AUC':>33s}")
    res = {}
    for name, p in [("video features only", pv), ("joints (BiGRU, 17 joints + feet)", pj), ("joints + video features", mix)]:
        res[name] = dict(pr=AP(yt, p), roc=AUC(yt, p), wrong_roc=AUC(yt[wrong], p[wrong]))
        print(f"{name:34s}{res[name]['pr']:12.3f}{res[name]['roc']:9.3f}{res[name]['wrong_roc']:33.3f}")
    print(f"\nsame test jumps: adding the video features changes PR-AUC by {AP(yt, mix) - AP(yt, pj):+.3f}  (95% CI {lo:+.3f} to {hi:+.3f})")
    print(f"always ok {yt.mean():.3f}; went-wrong jumps {wrong.sum()} ({yt[wrong].sum()} under)")
    json.dump(dict(C=C, results=res, ci=[lo, hi]), open(os.path.join(a.out, "results.json"), "w"), indent=1)
    t.assign(video_prob=pv).to_csv(os.path.join(a.out, "preds.csv"), index=False)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
