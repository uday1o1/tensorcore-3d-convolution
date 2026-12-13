"""Accuracy against cost for the trained placements (paper/figures/contrasts.pdf).

x: training step time as a multiple of kernel 3's, as in Table I. y: liver Dice
of an UpKern arm minus continued kernel 3 in the same chain (family A of
results/training_study.json). Small markers are the chains; the large marker
is the mean over chains with its two-sided 95% t interval. 3-3-5-5 is a single
run from chain 1, drawn as an open marker. The dashed line is the target
effect, the gains MedNeXt reports for uniform kernel 5 over kernel 3 on BTCV and
AMOS22, averaged and rounded down.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_numbers import cost_stats, study  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
COLOR = {"3-3-5-5": "#E69F00", "3-5-5-7": "#0072B2", "5-5-5-5": "#D55E00"}  # as in cost_reach
CHAIN_MARKER = {"1": "o", "2": "s", "3": "^"}
OFFSET = 0.025  # chains drawn just left of the mean, so neither hides the other


def main():
    d = study()
    _, cost, _ = cost_stats()
    ref = cost["3-3-3-3"]["train_ms"][0]
    x = {p: cost[p]["train_ms"][0] / ref for p in COLOR}
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.axhline(0, color="0.3", lw=0.6)
    ax.axhline(d["design"]["design_effect"], color="0.3", lw=0.6, ls="--")
    ax.annotate("target effect", (1.0, d["design"]["design_effect"]), xytext=(0, 2),
                textcoords="offset points", fontsize=7, color="0.3", va="bottom")
    ax.annotate("continued kernel 3", (1.6, 0), xytext=(0, 2), ha="center",
                textcoords="offset points", fontsize=7, color="0.3", va="bottom")
    for p in ("3-5-5-7", "5-5-5-5"):
        fam = d["family_a"][p]
        for c, v in fam["per_chain"].items():
            ax.plot(x[p] - OFFSET, v["liver"], CHAIN_MARKER[c], color=COLOR[p], ms=3,
                    mew=0, alpha=0.8)
        m, (lo, hi) = fam["liver"]["mean"], fam["liver"]["ci95"]
        ax.errorbar(x[p] + OFFSET, m, yerr=[[m - lo], [hi - m]], fmt="o", color=COLOR[p],
                    ms=5, elinewidth=0.8, capsize=2)
        ax.annotate(p, (x[p] + OFFSET, hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7, color=COLOR[p])
    single = d["single_runs"]["3-3-5-5 minus continued (chain 1)"]
    ax.plot(x["3-3-5-5"], single, "o", mfc="white", mec=COLOR["3-3-5-5"], ms=4, mew=0.9)
    ax.annotate("3-3-5-5", (x["3-3-5-5"], single), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=7, color=COLOR["3-3-5-5"])
    for c, mk in CHAIN_MARKER.items():
        ax.plot([], [], mk, color="0.4", ms=3, mew=0, label=f"chain {c}")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.6, 0.86), ncol=3,
              handletextpad=0.1, columnspacing=0.8, fontsize=7)
    ax.set_ylim(top=1.15 * d["design"]["design_effect"])  # room for the line's label
    ax.set_xlabel("Training step time (multiple of 3-3-3-3)")
    ax.set_ylabel("Liver Dice minus continued")
    ax.set_xlim(0.95, 2.1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(HERE / "contrasts.pdf",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
