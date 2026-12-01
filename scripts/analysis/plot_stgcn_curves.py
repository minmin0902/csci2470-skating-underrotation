"""Training curves of the ST-GCN++ runs: train loss and val PR-AUC after every epoch, one line per seed.

Reads the Oscar logs (no GPU, no retraining) and makes one column per setting.
The dot on each line is the epoch with the best val PR-AUC: the weights early stopping keeps.

  python scripts/analysis/plot_stgcn_curves.py        # results/stgcn/logs/*.out -> results/stgcn/training_curves.png (+ .pdf)
  python scripts/analysis/plot_stgcn_curves.py --logs results/stgcn/logs/stgcn_9828989.out --out default_only.png
"""
import argparse, glob, os, re
import matplotlib
matplotlib.use("Agg")                                                  # save to a file, no window
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EPOCH = re.compile(r"\s+epoch\s+(\d+)\s+loss ([\d.]+)\s+val PR-AUC ([\d.]+)")
# options printed in the log -> column title, in the order we want the columns
NAMES = {"defaults": "default (AdamW)", "--base 32": "smaller model (--base 32)", "--drop 0.2": "dropout 0.2",
         "--feats j,b": "joints + bones", "--opt sgd --lr 0.1 --wd 0.0005 --cosine": "SGD + cosine (PYSKL)"}
LOSS, VAL = "#257de0", "#f47230"                                      # blue, orange
LOSS_MAX = 1.3                                                         # top of the loss axis (SGD's first epochs go higher)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_log(path):
    """-> (options, seeds): seeds is a list of runs, each a list of (epoch, train loss, val PR-AUC)."""
    opts, seeds, cur = "?", [], []
    for line in open(path):
        if "options:" in line:
            opts = line.split("options:")[1].strip()
        m = EPOCH.match(line)
        if m:
            cur.append((int(m[1]), float(m[2]), float(m[3])))
        elif line.startswith("seed ") and cur:                         # "seed k: test ..." closes one run
            seeds.append(cur); cur = []
    return opts, seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=sorted(glob.glob("results/stgcn/logs/*.out")))
    ap.add_argument("--out", default="results/stgcn/training_curves.png")
    a = ap.parse_args()
    runs = [r for r in map(read_log, a.logs) if r[1]]
    order = list(NAMES)
    runs.sort(key=lambda r: order.index(r[0]) if r[0] in order else len(order))
    assert runs, "no finished runs found in the logs"

    fig, axes = plt.subplots(2, len(runs), figsize=(3.1 * len(runs), 5.4), sharex="col", sharey="row", squeeze=False)
    for c, (opts, seeds) in enumerate(runs):
        top, bot = axes[0, c], axes[1, c]
        for s in seeds:
            ep, loss, val = zip(*s)
            b = max(range(len(val)), key=val.__getitem__)              # best val epoch
            top.plot(ep, loss, color=LOSS, lw=1.2, alpha=0.8)
            bot.plot(ep, val, color=VAL, lw=1.2, alpha=0.8)
            for ax, y, col in ((top, loss, LOSS), (bot, val, VAL)):
                ax.plot(ep[b], y[b], "o", ms=6, color=col, mec="white", mew=1.2, zorder=3)
        top.set_title(f"{NAMES.get(opts, opts)}\n{len(seeds)} seeds", fontsize=10, color=TEXT)
        bot.set_xlabel("epoch", color=TEXT2)
        highest = max(l for s in seeds for _, l, _ in s)
        if highest > LOSS_MAX:                                         # say so instead of hiding it
            top.text(0.97, 0.95, f"first epochs off scale\n(loss up to {highest:.1f})", transform=top.transAxes,
                     ha="right", va="top", fontsize=7, color=TEXT2)
    axes[0, 0].set_ylim(0.2, LOSS_MAX)                                 # rows share y, so this sets the whole row
    axes[0, 0].set_ylabel("train loss", color=TEXT2)
    axes[1, 0].set_ylabel("val PR-AUC", color=TEXT2)
    for ax in axes.flat:                                               # light grid, no box around the panels
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)

    keys = [Line2D([], [], color=LOSS, lw=1.5, label="train loss (one line per seed)"),
            Line2D([], [], color=VAL, lw=1.5, label="val PR-AUC (one line per seed)"),
            Line2D([], [], ls="", marker="o", ms=6, color=TEXT2, mec="white", label="best val epoch = weights we keep")]
    fig.legend(handles=keys, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.93),
               labelcolor=TEXT)
    fig.suptitle("ST-GCN++ on 2D joints: train loss keeps going down, but val PR-AUC stops improving",
                 fontsize=11, color=TEXT, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    fig.savefig(os.path.splitext(a.out)[0] + ".pdf")
    print(f"saved {a.out} (+ .pdf) from {len(runs)} logs")


if __name__ == "__main__":
    main()
