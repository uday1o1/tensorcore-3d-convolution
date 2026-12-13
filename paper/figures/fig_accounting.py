"""cuDNN against the windowed path on Im2win's conv9 layer, per RTX 3090 host
(paper/figures/accounting.pdf).

The windowed bar stacks the Im2win kernel and the window materialization it
needs; cuDNN's single call includes the equivalent rearrangement. The values
come from make_numbers.accounting(), the computation behind the paper's
numbers, and the bar-end labels are the paper's printed values.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_numbers import accounting, fixed  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "hatch.linewidth": 0.6, "hatch.color": "white"})
# Okabe-Ito, colour-blind safe; the materialization is also hatched so the
# three segments stay distinct in greyscale.
CUDNN, KERNEL, MATER = "#0072B2", "#D55E00", "#E69F00"


def mid(x):
    return (x[0] + x[1]) / 2


def main():
    hosts = accounting()
    fig, ax = plt.subplots(figsize=(3.5, 1.5))
    h, gap = 0.32, 0.04
    bar = dict(height=h, edgecolor="white", linewidth=0.6)
    for i, (host, v) in enumerate(hosts.items()):
        y = -i
        ax.barh(y + (h + gap) / 2, mid(v["cudnn"]), color=CUDNN,
                label="cuDNN" if i == 0 else None, **bar)
        k, t = mid(v["kernel"]), mid(v["transform"])
        ax.barh(y - (h + gap) / 2, k, color=KERNEL,
                label="Im2win kernel" if i == 0 else None, **bar)
        ax.barh(y - (h + gap) / 2, t, left=k, color=MATER, hatch="////",
                label="Window transform" if i == 0 else None, **bar)
        for yy, x, text in ((y + (h + gap) / 2, mid(v["cudnn"]), fixed(v["cudnn"], 3)),
                            (y - (h + gap) / 2, k + t, fixed(v["total"], 3))):
            ax.text(x + 0.03, yy, text, va="center", ha="left")
    ax.set_yticks([0, -1], list(hosts))
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Time on conv9 (ms)")
    ax.set_xlim(0, 2.75)
    ax.set_ylim(-1.6, 0.6)
    ax.xaxis.grid(True, color="0.85", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.legend(loc="upper center", ncol=3, frameon=False, handlelength=1.4,
               columnspacing=1.2, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.2)
    fig.savefig(HERE / "accounting.pdf",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
