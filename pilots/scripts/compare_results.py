"""Compare rotation-count accuracy between two pilot_v4 runs on the same clips
(e.g. original 25 fps vs RIFE 100 fps).

  python compare_results.py results_v4_25/results.csv results_v4_rife/results.csv --names 25fps RIFE

Uses unmarked jumps only (class == "ok", no '*' invalid mark), matched by clip name.
Prints accuracy overall and by planned rotations, how many clips each run fixed/broke,
and an exact McNemar test on the discordant pairs.
"""
import argparse
from math import comb

import pandas as pd


def mcnemar_exact(b, c):
    """two-sided exact McNemar p-value for b vs c discordant pairs"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(path):
    d = pd.read_csv(path, keep_default_na=False)
    d["correct"] = d["correct"].astype(str).str.lower() == "true"
    d = d[(d["class"] == "ok") & ~d["mark"].astype(str).str.contains(r"\*")]
    return d[["clip", "planned", "correct"]].set_index("clip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    args = ap.parse_args()
    na, nb = args.names
    a, b = load(args.a), load(args.b)
    m = a.join(b[["correct"]], how="inner", lsuffix=f"_{na}", rsuffix=f"_{nb}")
    ca, cb = m[f"correct_{na}"], m[f"correct_{nb}"]
    print(f"{len(m)} matched unmarked solo jumps\n")
    rows = [("overall", ca.mean(), cb.mean(), len(m))]
    for p, g in m.groupby("planned"):
        rows.append((f"{p:g} rot", g[f"correct_{na}"].mean(), g[f"correct_{nb}"].mean(), len(g)))
    print(f"{'':10s} {na:>8s} {nb:>8s} {'n':>5s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:8.0%} {r[2]:8.0%} {r[3]:5d}")
    fixed, broke = int((~ca & cb).sum()), int((ca & ~cb).sum())
    print(f"\n{nb} vs {na}: fixed {fixed}, broke {broke}, McNemar exact p = {mcnemar_exact(fixed, broke):.3f}")


if __name__ == "__main__":
    main()
