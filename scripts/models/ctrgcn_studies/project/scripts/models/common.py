"""Shared stuff for all models: turn joints into model input, binary labels, metrics, baselines.

Every model should use these so we compare on the exact same data and numbers.
"""
import os, sys
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from dataset import load_dataset  # noqa: E402

# Three joint formats, all 17 joints x 3 numbers per frame:
#  "coco2d" (joints_25fps_final.npz and the older 2D files): x, y pixels + confidence
#     0 nose, 1-4 eyes/ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles
#  "h36m3d" (joints3d_finefs.npz, FineFS): x, y, z
#     0 pelvis, 1-3 R hip/knee/ankle, 4-6 L hip/knee/ankle, 7 spine, 8 thorax, 9 neck, 10 head,
#     11-13 L shoulder/elbow/wrist, 14-16 R shoulder/elbow/wrist
#  "coco3d" (joints3d_sam3db.npz, SAM 3D Body): x, y, z, same joint order as coco2d
FORMATS = {
    "coco2d": dict(flip=[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], hip=[11, 12], top=[5, 6], ndim=2),
    "h36m3d": dict(flip=[0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13], hip=[0], top=[8], ndim=3),
    "coco3d": dict(flip=[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], hip=[11, 12], top=[5, 6], ndim=3),
}
FLIP = FORMATS["coco2d"]["flip"]                                    # kept for old code
MAX_T = 225                                                         # longest clip (9 s at 25 fps)


def guess_format(joints_file):
    b = os.path.basename(joints_file)
    if "sam3d" in b: return "coco3d"
    return "h36m3d" if "3d" in b else "coco2d"


def is_under(label):
    """Binary target: 1 = under-rotated (q, <, <<), 0 = ok."""
    return int(label != "ok")


def fill_nan(k):
    """Frames with no person are NaN: fill them by linear interpolation over time."""
    k = k.copy()
    t = np.arange(len(k))
    flat = k.reshape(len(k), -1)
    for c in range(flat.shape[1]):
        v = flat[:, c]
        ok = ~np.isnan(v)
        flat[:, c] = np.interp(t, t[ok], v[ok]) if ok.any() else 0.0
    return flat.reshape(k.shape)


def normalize(k, fmt="coco2d"):
    """(T,17,3) -> (T,17,3): positions centered on the hips every frame, scaled by torso length.
    2D keeps the confidence as the 3rd number; 3D keeps x, y, z."""
    f = FORMATS[fmt]; k = fill_nan(k); d = f["ndim"]
    pos, rest = k[..., :d], k[..., d:]
    hip = pos[:, f["hip"]].mean(1, keepdims=True)
    top = pos[:, f["top"]].mean(1, keepdims=True)
    torso = np.median(np.linalg.norm((top - hip)[:, 0], axis=-1))
    pos = (pos - hip) / max(torso, 1e-6)
    return np.concatenate([pos, rest], -1).astype(np.float32)


def make_arrays(rows, fmt="coco2d"):
    """-> X (N, MAX_T, 51), mask (N, MAX_T), y (N,)"""
    X = np.zeros((len(rows), MAX_T, 17, 3), np.float32)
    M = np.zeros((len(rows), MAX_T), np.float32)
    for i, r in enumerate(rows):
        k = normalize(r["kpts"], fmt)[:MAX_T]
        X[i, :len(k)] = k
        M[i, :len(k)] = 1
    y = np.array([is_under(r["label"]) for r in rows], np.float32)
    return X.reshape(len(rows), MAX_T, -1), M, y


def val_split(rows, frac=0.1, seed=2470):
    """Hold out 10% of the *training programs* for early stopping / picking the threshold."""
    progs = sorted({r["sample"] for r in rows})
    rng = np.random.default_rng(seed)
    val = set(rng.choice(progs, int(len(progs) * frac), replace=False))
    return [r for r in rows if r["sample"] not in val], [r for r in rows if r["sample"] in val]


def best_threshold(y, p):
    """Threshold with the best F1 (pick it on validation, then use it on test)."""
    cands = np.unique(p)
    f1 = [precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2] for t in cands]
    return float(cands[int(np.argmax(f1))])


def scores(y, p, thr):
    """PR-AUC (main number), ROC-AUC, and precision / recall / F1 for 'under-rotated' at the given threshold."""
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= thr, average="binary", zero_division=0)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": pr, "recall": rc, "f1": f1}


def baselines(train, test):
    """Non-deep baselines on the test set: always ok, and 'guess from the jump type only'."""
    y = np.array([is_under(r["label"]) for r in test])
    out = {"always ok": {"pr_auc": y.mean(), "roc_auc": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}}
    # rate of under-rotation per jump name in train (e.g. 4Lz), fall back to rotation count, then overall
    def rate(key):
        d = {}
        for r in train:
            d.setdefault(r[key], []).append(is_under(r["label"]))
        return {k: np.mean(v) for k, v in d.items()}
    by_jump, by_rot, overall = rate("jump"), rate("rotations"), np.mean([is_under(r["label"]) for r in train])
    prior = lambda r: by_jump.get(r["jump"], by_rot.get(r["rotations"], overall))  # noqa: E731
    tr_y = np.array([is_under(r["label"]) for r in train]); tr_p = np.array([prior(r) for r in train])
    out["jump-type prior"] = scores(y, np.array([prior(r) for r in test]), best_threshold(tr_y, tr_p))
    return out
