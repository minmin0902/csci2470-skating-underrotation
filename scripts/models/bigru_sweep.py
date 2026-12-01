"""Run the BiGRU experiments in parallel (one process per seed) and print a progress table every minute.

Works in any terminal (e.g. VS Code's). Stop it any time with Ctrl-C and start it again with the same command:
every seed whose log already has its result is skipped.

python scripts/models/bigru_sweep.py val     # settings screen on val only (test never used): 6 settings x 2 inputs x 3 seeds
python scripts/models/bigru_sweep.py final   # best val setting per input, 5 seeds, test numbers (+ matched plain-TCN rerun)
python scripts/models/bigru_sweep.py all     # val, then final (also what runs with no argument, e.g. VS Code's Run button)

The setting for each input is the one with the highest mean val PR-AUC over the seeds (rule fixed before any test run).
Outputs in results/bigru/: val_sweep.csv, val_sweep/logs/, chosen.json, final_2d.json, final_3d.json (+ .log),
tcn_rerun_2d.json, tcn_rerun_3d.json; per-clip predictions in results/preds/bigru_2d.csv and bigru_3d.csv.
With --out results/<name> everything goes there instead, and the predictions to results/preds/<name>_2d.csv / _3d.csv.
On Oscar (GPU, several runs share it): sbatch slurm/bigru.sh
"""
import argparse, csv, json, os, re, shlex, signal, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SAME = ["--same_clips_as", "joints_25fps_final.npz", "joints3d_sam3db.npz"]
INPUTS = {"2d": "joints_25fps_final.npz", "3d": "joints3d_sam3db.npz"}
LABELS = {"2d": "2D final", "3d": "3D SAM 3D Body"}
GRID = {"base": [], "h32": ["--hidden", "32"], "h128": ["--hidden", "128"], "L1": ["--layers", "1"],
        "drop0.4": ["--drop", "0.4"], "lr5e-4": ["--lr", "5e-4"]}  # base = --hidden 64 --layers 2 --drop 0.2 --lr 1e-3
SEED_RE = re.compile(r"^seed (\d+): .*?val pr_auc ([0-9.]+)", re.M)
EPOCH_RE = re.compile(r"^  seed (\d+) epoch (\d+): val pr_auc [0-9.]+, best ([0-9.]+)", re.M)


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return ""


def seed_val(log, seed):
    """val PR-AUC of `seed` if its log already has the seed's final line, else None."""
    for s, v in SEED_RE.findall(read(log)):
        if int(s) == seed:
            return float(v)
    return None


def val_log(out, ik, ck, s):
    return os.path.join(out, "val_sweep", "logs", f"{ik}_{ck}_s{s}.log")


def val_jobs(a):
    jobs = []
    for ik, jf in INPUTS.items():
        for ck, extra in GRID.items():
            for s in range(a.seeds):
                log = val_log(a.out, ik, ck, s)
                if seed_val(log, s) is not None:
                    continue
                args = ["scripts/models/bigru.py", "--joints", jf, "--val_only", "--seeds", "1", "--seed_from", str(s),
                        "--threads", "1", "--log_epochs", *SAME, *extra, *a.extra]
                jobs.append((f"{ik} {ck} seed {s}", args, log, 1))
    return jobs


def val_summary(a):
    rows, chosen = [], {}
    for ik in INPUTS:
        for ck, extra in GRID.items():
            v = [x for x in (seed_val(val_log(a.out, ik, ck, s), s) for s in range(a.seeds)) if x is not None]
            rows.append({"input": ik, "setting": ck, "args": " ".join(extra) or "(defaults)", "seeds_done": len(v),
                         "val_pr_auc_mean": round(statistics.mean(v), 4) if v else "",
                         "val_pr_auc_std": round(statistics.pstdev(v), 4) if v else "",
                         "per_seed": " ".join(f"{x:.3f}" for x in v)})
        full = [r for r in rows if r["input"] == ik and r["seeds_done"] == a.seeds]
        if len(full) == len(GRID):
            chosen[ik] = max(full, key=lambda r: r["val_pr_auc_mean"])["setting"]
    print("\nval PR-AUC per setting (mean ± std over seeds; the test set is not used here)")
    for ik in INPUTS:
        for r in sorted((r for r in rows if r["input"] == ik), key=lambda r: -(r["val_pr_auc_mean"] or -1)):
            mean = f"{r['val_pr_auc_mean']:.3f} ± {r['val_pr_auc_std']:.3f}" if r["seeds_done"] else "  -  "
            mark = "   <- chosen" if chosen.get(ik) == r["setting"] else ""
            print(f"  {ik} {r['setting']:8s} {mean}  ({r['seeds_done']}/{a.seeds} seeds: {r['per_seed']}){mark}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "val_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    if len(chosen) == len(INPUTS):
        with open(os.path.join(a.out, "chosen.json"), "w") as f:
            json.dump({ik: {"setting": ck, "args": GRID[ck]} for ik, ck in chosen.items()}, f, indent=1)
    return chosen


def final_jobs(a):
    with open(os.path.join(a.out, "chosen.json")) as f:
        chosen = json.load(f)
    rel = os.path.relpath(a.out, ROOT)
    jobs = []
    n = min(5, a.workers)  # processes per BiGRU final run (its 5 seeds in parallel)
    for ik, jf in INPUTS.items():
        if not os.path.exists(os.path.join(a.out, f"final_{ik}.json")):
            args = ["scripts/models/bigru.py", "--joints", jf, "--seeds", "5", "--jobs", str(n), "--threads", "1",
                    "--log_epochs", *SAME, *chosen[ik]["args"], *a.extra, "--save_preds", f"results/preds/{os.path.basename(a.out)}_{ik}.csv",
                    "--out", f"{rel}/final_{ik}.json"]
            jobs.append((f"BiGRU {ik} ({chosen[ik]['setting']}) 5 seeds", args, os.path.join(a.out, f"final_{ik}.log"), n))
        if not a.no_tcn and not os.path.exists(os.path.join(a.out, f"tcn_rerun_{ik}.json")):
            args = ["scripts/models/tcn.py", "--joints", jf, "--seeds", "5", *SAME, "--out", f"{rel}/tcn_rerun_{ik}.json"]
            jobs.append((f"TCN {ik} rerun 5 seeds", args, os.path.join(a.out, f"tcn_rerun_{ik}.log"), 1))
    return jobs


def final_summary(a):
    print("\ntest set, mean ± std over 5 seeds (README format):")
    for ik in INPUTS:
        p = os.path.join(a.out, f"final_{ik}.json")
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            m = {k: statistics.mean(r[k] for r in d["runs"]) for k in ("pr_auc", "roc_auc", "f1")}
            sd = statistics.pstdev(r["pr_auc"] for r in d["runs"])
            print(f"| BiGRU | {LABELS[ik]} | {m['pr_auc']:.3f} ± {sd:.3f} (ensemble {d['ensemble']['pr_auc']:.3f}) "
                  f"| {m['roc_auc']:.3f} | {m['f1']:.2f} |")
        t = os.path.join(a.out, f"tcn_rerun_{ik}.json")
        if os.path.exists(t):
            with open(t) as f:
                runs = json.load(f)["tcn"]
            print(f"  (matched plain-TCN rerun, {ik}: PR-AUC {statistics.mean(r['pr_auc'] for r in runs):.3f} ± "
                  f"{statistics.pstdev(r['pr_auc'] for r in runs):.3f}, ROC-AUC {statistics.mean(r['roc_auc'] for r in runs):.3f})")


def progress(jobs, state, t0):
    n = lambda s: sum(v == s for v in state.values())  # noqa: E731
    failed = [k for k, v in state.items() if v.startswith("FAILED")]
    print(f"\n[{time.strftime('%H:%M')}, {(time.time() - t0) / 60:.0f} min] done {n('done')}/{len(jobs)}, "
          f"running {n('running')}, waiting {n('waiting')}" + (f", FAILED {len(failed)}" if failed else ""), flush=True)
    for name, _, log, _ in jobs:
        if state[name] == "running":
            last = {}
            for s, ep, best in EPOCH_RE.findall(read(log)):
                last[s] = f"epoch {ep}, best val {best}"
            print(f"  {name:28s} " + ("; ".join(last[s] for s in sorted(last)) or "loading data"), flush=True)
    for k in failed:
        print(f"  {k}: {state[k]}", flush=True)


def run_jobs(jobs, workers, a):
    """jobs: (name, args, log, n_processes). Starts jobs in order while at most `workers` processes (1 CPU thread
    each) run at once, so the runs fit in memory; Ctrl-C stops them all."""
    if not jobs:
        return True
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", KMP_WARNINGS="0")
    state = {name: "waiting" for name, _, _, _ in jobs}
    procs, stop, slots = set(), threading.Event(), threading.Condition()
    busy = [0]

    def go(job):
        name, args, log, cost = job
        cost = min(cost, workers)
        with slots:
            slots.wait_for(lambda: stop.is_set() or busy[0] + cost <= workers)
            if stop.is_set():
                return
            busy[0] += cost
        try:
            os.makedirs(os.path.dirname(log), exist_ok=True)
            state[name] = "running"
            with open(log, "w") as f:
                f.write("$ " + " ".join(shlex.quote(x) for x in [a.python, *args]) + "\n"); f.flush()
                p = subprocess.Popen([a.python, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
                procs.add(p); rc = p.wait(); procs.discard(p)
            state[name] = "done" if rc == 0 else f"FAILED (exit {rc}), see {os.path.relpath(log, ROOT)}"
        finally:
            with slots:
                busy[0] -= cost; slots.notify_all()

    print(f"{len(jobs)} runs, up to {workers} processes at a time. Ctrl-C stops; run the same command again to continue.",
          flush=True)
    t0, ex = time.time(), ThreadPoolExecutor(len(jobs))
    futs = []
    try:
        for j in jobs:  # submit in order, one at a time, so jobs start in list order
            futs.append(ex.submit(go, j)); time.sleep(0.2)
        while not all(f.done() for f in futs):
            for _ in range(a.every):
                if all(f.done() for f in futs):
                    break
                time.sleep(1)
            progress(jobs, state, t0)
    except KeyboardInterrupt:
        stop.set(); ex.shutdown(wait=False, cancel_futures=True)
        with slots:
            slots.notify_all()
        for p in list(procs):
            p.terminate()
        print("\nstopped. Finished seeds are kept; run the same command again to continue.", flush=True)
        sys.exit(130)
    ex.shutdown()
    return all(v == "done" for v in state.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all", choices=["val", "final", "all"], help="default: all")
    ap.add_argument("--python", default=sys.executable, help="a Python that has torch (default: the one running this)")
    # each run holds ~0.7 GB; on a 24 GB laptop 12 at once pushed the Mac into swap and made everything ~3x slower
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)  # Slurm: -c
    ap.add_argument("--workers", type=int, default=min(6, cpus), help="val runs at the same time (default 6)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per setting in the val screen")
    ap.add_argument("--every", type=int, default=60, help="seconds between progress tables")
    ap.add_argument("--no_tcn", action="store_true", help="final: skip the matched plain-TCN rerun")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bigru"), help=argparse.SUPPRESS)
    ap.add_argument("--extra", default="", help=argparse.SUPPRESS)  # extra bigru.py args, for quick checks
    a = ap.parse_args()
    a.out, a.extra = os.path.abspath(a.out), shlex.split(a.extra)
    if subprocess.run([a.python, "-c", "import torch"], capture_output=True).returncode != 0:
        sys.exit(f"{a.python} can't import torch: pass --python /path/to/env/bin/python")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    if a.stage in ("val", "all"):
        ok = run_jobs(val_jobs(a), a.workers, a)
        chosen = val_summary(a)
        if not ok or len(chosen) < len(INPUTS):
            sys.exit("\nval screen not complete (see FAILED above); run the same command again.")
    if a.stage in ("final", "all"):
        ok = run_jobs(final_jobs(a), a.workers, a)
        final_summary(a)
        if not ok:
            sys.exit("\nsome final runs failed (see FAILED above).")


if __name__ == "__main__":
    main()
