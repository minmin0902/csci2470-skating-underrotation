"""Finer labels for BiGRU: does training on the level of under-rotation (ok < q < '<' < '<<') help, compared with
the plain ok / under-rotated target? Same clips, split, metric and seeds as bigru_sweep.py; only the target changes.

For each input, with the architecture picked on val in results/bigru/chosen.json (2D: 1 GRU layer, 3D: base):
  binary          the usual target, rerun in the same job (the matched baseline)
  ordinal         one severity score with a learned cut-off per level, scored by "at least q" (bigru.py --target ordinal)
  aux0.5, aux1    the binary head as before plus an ordinal head on the same features, loss weight 0.5 / 1 (--aux)
5 seeds each. The variant with the best mean val PR-AUC is the one to use (rule fixed before running); test is shown
for every variant, so the comparison is visible. Every variant reports the same binary PR-AUC as the README table,
plus how well it separates q, < and << from ok (scripts/analysis/label_levels.py).

python scripts/models/bigru_labels.py        # on Oscar: sbatch slurm/bigru_labels.sh (~15 min on one GPU)
Outputs in results/bigru_labels/: <input>_<variant>.json + .log, preds/<input>_<variant>.csv, summary.csv.
Stop it any time and start it again: finished runs are skipped.
"""
import argparse, csv, json, os, shlex, statistics, subprocess, sys

from bigru_sweep import ROOT, SAME, INPUTS, LABELS, run_jobs

sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
from label_levels import analyse  # noqa: E402

VARIANTS = {"binary": [], "ordinal": ["--target", "ordinal"], "aux0.5": ["--aux", "0.5"], "aux1": ["--aux", "1"]}


def jobs_to_run(a):
    with open(os.path.join(ROOT, "results", "bigru", "chosen.json")) as f:
        arch = {ik: v["args"] for ik, v in json.load(f).items()}
    rel = os.path.relpath(a.out, ROOT)
    jobs = []
    for ik, jf in INPUTS.items():
        for vk, extra in VARIANTS.items():
            if os.path.exists(os.path.join(a.out, f"{ik}_{vk}.json")):
                continue
            args = ["scripts/models/bigru.py", "--joints", jf, "--seeds", str(a.seeds), "--jobs", str(a.seeds),
                    "--threads", "1", "--log_epochs", *SAME, *arch[ik], *extra, *a.extra,
                    "--save_preds", f"{rel}/preds/{ik}_{vk}.csv", "--out", f"{rel}/{ik}_{vk}.json"]
            jobs.append((f"{ik} {vk}", args, os.path.join(a.out, f"{ik}_{vk}.log"), a.seeds))
    return jobs


def summary(a):
    from scipy.stats import ttest_ind
    rows = []
    for ik in INPUTS:
        base, part = None, []
        for vk in VARIANTS:
            p = os.path.join(a.out, f"{ik}_{vk}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            runs = d["runs"]
            col = lambda k: [r[k] for r in runs]  # noqa: E731
            r = {"input": ik, "variant": vk, "setting": d["setting"],
                 "val_pr_auc": statistics.mean(col("val_pr_auc")), "val_std": statistics.pstdev(col("val_pr_auc")),
                 "test_pr_auc": statistics.mean(col("pr_auc")), "test_std": statistics.pstdev(col("pr_auc")),
                 "ensemble": d["ensemble"]["pr_auc"], "roc_auc": statistics.mean(col("roc_auc")),
                 "f1": statistics.mean(col("f1")), "per_seed": " ".join(f"{x:.3f}" for x in col("pr_auc"))}
            if vk == "binary":
                base = col("pr_auc")
            elif base:
                r["diff_vs_binary"] = r["test_pr_auc"] - statistics.mean(base)
                r["welch_p"] = float(ttest_ind(col("pr_auc"), base, equal_var=False).pvalue)
            lv = analyse(os.path.join(a.out, "preds", f"{ik}_{vk}.csv"))
            r.update({k: v for k, v in lv.items() if k.startswith(("auc_", "spearman", "mean_", "recall_", "ok_"))})
            part.append(r)
        if part:
            max(part, key=lambda r: r["val_pr_auc"])["chosen_on_val"] = True
        rows += part
    if not rows:
        return
    print(f"\ntest set, {a.seeds} seeds (mean ± std); the variant with the best val PR-AUC is marked *")
    print(f"{'':12s}{'val PR-AUC':>14s}{'test PR-AUC':>16s}{'ens':>7s}{'ROC':>7s}{'F1':>6s}{'vs binary':>16s}"
          f"{'AUC vs ok: q    <    <<':>27s}{'spearman':>10s}")
    for r in rows:
        diff = f"{r['diff_vs_binary']:+.3f} p={r['welch_p']:.2f}" if "diff_vs_binary" in r else ""
        print(f"{r['input'] + ' ' + r['variant'] + (' *' if r.get('chosen_on_val') else ''):12s}"
              f"{r['val_pr_auc']:8.3f}±{r['val_std']:.3f}{r['test_pr_auc']:10.3f}±{r['test_std']:.3f}"
              f"{r['ensemble']:7.3f}{r['roc_auc']:7.3f}{r['f1']:6.2f}{diff:>16s}{'':6s}"
              + "".join(f"{r['auc_' + l]:5.2f}" for l in ("q", "<", "<<")) + f"{r['spearman']:10.2f}")
    os.makedirs(a.out, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"saved -> {os.path.relpath(os.path.join(a.out, 'summary.csv'), ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable, help="a Python that has torch (default: the one running this)")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    ap.add_argument("--workers", type=int, default=min(10, cpus), help="processes at once (each run uses --seeds)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--every", type=int, default=60, help="seconds between progress tables")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bigru_labels"), help=argparse.SUPPRESS)
    ap.add_argument("--extra", default="", help=argparse.SUPPRESS)  # extra bigru.py args, for quick checks
    a = ap.parse_args()
    a.out, a.extra = os.path.abspath(a.out), shlex.split(a.extra)
    if subprocess.run([a.python, "-c", "import torch"], capture_output=True).returncode != 0:
        sys.exit(f"{a.python} can't import torch: pass --python /path/to/env/bin/python")
    ok = run_jobs(jobs_to_run(a), a.workers, a)
    summary(a)
    if not ok:
        sys.exit("\nsome runs failed (see FAILED above); run the same command again.")


if __name__ == "__main__":
    main()
