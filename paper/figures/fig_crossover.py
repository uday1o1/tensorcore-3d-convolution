"""Crossover map on the RTX 3090 (paper/figures/crossover.pdf).

The ratio of cuDNN time to windowed time against kernel size, one line per
channel width, for dense and for depthwise convolution; above 1 the windowed
path is faster. Each configuration's ratio is the median of seven trials, and
each point is the geometric mean of that ratio over the grid's three spatial
extents (16, 32 and 64 cubed). The rows come from make_numbers.crossover_map(),
which checks them against the run's log.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_numbers import crossover_map  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "ytick.minor.width": 0.4})
# Okabe-Ito, colour-blind safe, with a marker and line style per width so the
# lines stay distinct in greyscale.
STYLE = {30: ("#0072B2", "o", "-"), 60: ("#E69F00", "s", "--"),
         120: ("#009E73", "^", "-."), 240: ("#D55E00", "D", ":")}


def main():
    rows = crossover_map()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    plotted = []
    for ax, mode in zip(axes, ("dense", "depthwise")):
        sel = [r for r in rows if r.get("mode", "dense") == mode]
        ks = sorted({r["k"] for r in sel})
        for width, (color, marker, ls) in STYLE.items():
            ys = []
            for k in ks:
                cell = [r["ratio"] for r in sel if r["C"] == width and r["k"] == k]
                assert len(cell) == 3, (mode, width, k)
                ys.append(math.exp(sum(map(math.log, cell)) / 3))
            ax.plot(ks, ys, color=color, marker=marker, linestyle=ls, linewidth=1.1,
                    markersize=3.5, markeredgecolor="white", markeredgewidth=0.4,
                    label=f"C={width}")
            plotted += ys
        ax.axhline(1, color="0.4", linewidth=0.6, zorder=0)
        ax.set_xticks(ks)
        ax.set_xlabel("Kernel size")
        ax.text(0.05, 0.95, mode.capitalize(), transform=ax.transAxes, va="top")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax = axes[0]
    ax.set_yscale("log")
    lo, hi = min(plotted) / 1.15, max(plotted) * 1.15
    ticks = [t for t in (0.25, 0.4, 0.6, 0.8, 1, 1.5, 2, 3) if lo <= t <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(lo, hi)
    ax.set_ylabel("cuDNN / windowed time")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               handlelength=2.0, handletextpad=0.4, columnspacing=0.9,
               bbox_to_anchor=(0.54, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.2, w_pad=0.6)
    fig.savefig(HERE / "crossover.pdf",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
