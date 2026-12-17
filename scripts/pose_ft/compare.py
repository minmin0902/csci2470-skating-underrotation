"""Compare the pretrained TCN baseline and three classifiers on the same solo jumps."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "ours"
SPLIT = DATA / "pose_ft80" / "jump_split.json"
RESULTS = ROOT / "results" / "pose_ft80"
METRICS = ["val_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1"]
FIELDS = ["pose", "classifier", "seed", "epochs", *METRICS]
RUNS = [("pretrained", "TCN"), ("fine-tuned", "TCN"), ("fine-tuned", "BiGRU"), ("fine-tuned", "ST-GCN++")]


def summarize(path):
    """Rebuild the classification table from the saved seed scores without a GPU."""
    rows = defaultdict(dict)
    with path.open() as fp:
        for row in csv.DictReader(fp):
            key = row["pose"], row["classifier"]
            seed = int(row["seed"])
            if key not in RUNS or seed in rows[key]:
                raise ValueError(f"Unexpected or repeated entry: {key} / {seed}")
            values = {m: float(row[m]) for m in METRICS}
            if not all(0 <= value <= 1 for value in values.values()):
                raise ValueError(f"Invalid score: {key} / {seed}")
            rows[key][seed] = values
    print("Pose / classifier      Val AP       Test AP ± SD    ROC-AUC    Prec.  Recall      F1")
    for key in RUNS:
        if set(rows[key]) != set(range(5)):
            raise ValueError(f"Expected seeds 0 to 4 for {key}")
        scores = list(rows[key].values())
        val, ap, roc, prec, recall, f1 = (mean(row[m] for row in scores) for m in METRICS)
        sd = pstdev(row["pr_auc"] for row in scores)
        print(
            f"{' / '.join(key):23} {val:.4f}   {ap:.4f} ± {sd:.4f}    {roc:.4f}   {prec:.4f}  {recall:.4f}  {f1:.4f}"
        )
    before, after = [rows[key] for key in RUNS[:2]]
    changes = [after[i]["pr_auc"] - before[i]["pr_auc"] for i in range(5)]
    print(f"TCN AP change {mean(changes):+.4f}, positive in {sum(x > 0 for x in changes)}/5 seeds")


def arrays(path, split):
    """Use the saved order so the same seed shuffles the same jumps in every condition."""
    import numpy as np
    import tcn

    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        names = z["names"].tolist()
        if len(names) != 2934 or len(set(names)) != 2934:
            raise ValueError("Expected all 2,934 solo clips before removing invalid jumps")
    data = tcn.load_dataset(joints=str(path.resolve()))
    by_name = {row["name"]: row for row in data}
    parts = [[by_name[n] for n in split[g]] for g in ("train", "validation", "test")]
    counts = [(len(p), sum(r["label"] != "ok" for r in p)) for p in parts]
    if counts != [(2064, 293), (213, 27), (555, 92)]:
        raise ValueError(f"Unexpected jump counts: {counts}")
    programs = [{int(r["sample"]) for r in part} for part in parts]
    pose_ids = {int(n.split("_")[0][1:]) for n in split["pose_train"] + split["pose_val"]}
    if any(programs[i] & programs[j] for i in range(3) for j in range(i)) or pose_ids & (
        programs[1] | programs[2]
    ):
        raise ValueError("A training program leaked into validation or testing")
    formatted = [tcn.make_arrays(p, "coco2d") for p in parts]
    if not all(np.isfinite(x).all() for p in formatted for x in p):
        raise ValueError(f"Nonfinite normalized input in {path}")
    return formatted


def compare(joints, out):
    sys.path.insert(0, str(ROOT / "scripts" / "models"))
    import tcn
    import networks

    split = json.loads(SPLIT.read_text())
    sets = {
        "pretrained": arrays(DATA / "ablation" / "joints_25fps_rtm.npz", split),
        "fine-tuned": arrays(joints, split),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for pose, model in RUNS:
            args = SimpleNamespace(**split["params"], model=model)
            if model == "ST-GCN++":
                args.bs = 32
            run = tcn.run if model == "TCN" else networks.run
            for seed in split["seeds"]:
                result = run(seed, *sets[pose], args)
                writer.writerow(dict(pose=pose, classifier=model, seed=seed, **result))
                fp.flush()
                print(pose, model, seed, result, flush=True)
    summarize(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--summary",
        type=Path,
        nargs="?",
        const=RESULTS / "scores.csv",
        help="Read saved scores (default: the published table)",
    )
    group.add_argument("--joints", type=Path, help="Packed predictions from the fine-tuned RTMPose-x")
    parser.add_argument("--out", type=Path, help="New CSV for a training run")
    args = parser.parse_args()
    if args.summary:
        summarize(args.summary)
    elif not args.out:
        parser.error("Provide --out with --joints")
    else:
        compare(args.joints, args.out)


if __name__ == "__main__":
    main()
