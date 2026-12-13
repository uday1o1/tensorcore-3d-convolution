"""Cost against reach for every placement (paper/figures/cost_reach.pdf).

x: training step time (forward and backward, patch 128, batch 2, fp16) as a
multiple of kernel 3's, the mean of the repeated invocations on the training
GPU. y: reach, the 90% gradient-mass extent on the same real CT patches, mean
and SD over patches. Open markers are initialized networks, filled markers
trained ones (the trained value of an arm is its mean over chains; kernel 3's
is the continued arm). Values come from make_numbers.cost_stats() and
reach_stats(), the same computation as the text.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_numbers import cost_stats, reach_stats  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
# Okabe-Ito; the mirrored controls share a grey.
COLOR = {"3-3-3-3": "#000000", "3-3-5-5": "#E69F00", "3-5-5-7": "#0072B2",
         "5-5-5-5": "#D55E00", "5-5-3-3": "#999999", "7-5-5-3": "#999999"}


# Labels drawn left of their point, clear of the neighbouring trained error bars.
LEFT_LABEL = {"3-3-3-3", "3-3-5-5", "5-5-3-3", "7-5-5-3"}


def main():
    _, cost, _ = cost_stats()
    init, trained, _, _ = reach_stats()
    ref = cost["3-3-3-3"]["train_ms"][0]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for p, color in COLOR.items():
        x = cost[p]["train_ms"][0] / ref
        m, sd = init[p]["mass90"]["mean"], init[p]["mass90"]["sd"]
        ax.errorbar(x, m, yerr=sd, fmt="o", mfc="white", mec=color, ecolor=color,
                    ms=4, mew=0.9, elinewidth=0.6, capsize=1.5)
        if p in trained:
            tm, tsd = trained[p]
            ax.errorbar(x, tm, yerr=tsd, fmt="o", color=color, ms=4,
                        elinewidth=0.6, capsize=1.5)
            ax.plot([x, x], [m, tm], color=color, lw=0.4, ls=":", zorder=0)
        left = p in LEFT_LABEL
        ax.annotate(p, (x, m), xytext=(-4 if left else 4, 2), textcoords="offset points",
                    ha="right" if left else "left", fontsize=7,
                    color=color if color != "#999999" else "0.35")
    ax.set_xlim(left=0.6)  # room for the 3-3-3-3 label
    ax.set_xlabel("Training step time (multiple of 3-3-3-3)")
    ax.set_ylabel("Reach, 90% gradient mass (voxels)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.plot([], [], "o", mfc="white", mec="0.2", ms=4, label="random init.")
    ax.plot([], [], "o", color="0.2", ms=4, label="trained")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(HERE / "cost_reach.pdf",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
