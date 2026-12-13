"""Learning curves of the trained placement study (paper/figures/curves.pdf).

Reads nnU-Net's per-epoch "Average global foreground Dice" from each run's
training log. nnU-Net computes it on the validation patches sampled during
training, so it estimates, and does not equal, the full-volume Dice of the
final evaluation.

A base trains epochs 0 to 149. Its continued and UpKern runs number their own
epochs from 0 again and are drawn after the base, on epochs 150 to 299. A resumed run's log repeats the epochs after its last save;
the last occurrence of each epoch is kept. Curves are 10-epoch moving averages.
Where a configuration has several chains, the line is their mean and the band
their range.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "curves.pdf"
sys.path.insert(0, str(HERE.parent))
from make_numbers import CURVE_LOGS, CURVE_SMOOTH, LOGS, complete_chains, dice_by_epoch  # noqa: E402

# Colour-blind-safe (Okabe-Ito); the UpKern arms are dashed and dotted for
# greyscale, and the two solid kernel 3 lines occupy separate epoch ranges.
STYLE = {
    "base": ("#000000", "-"),
    "continued": ("#0072B2", "-"),
    "3-5-5-7": ("#D55E00", "--"),
    "5-5-5-5": ("#009E73", ":"),
}
def curve(path, cls):
    d = dice_by_epoch(path)
    if sorted(d) != list(range(150)):
        raise SystemExit(f"{path.name}: epochs {min(d)} to {max(d)}, {len(d)} of 150")
    y = np.array([d[e][cls] for e in range(150)])
    k = CURVE_SMOOTH
    return np.convolve(y, np.ones(k) / k, mode="valid"), np.arange(k - 1, 150)


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    chains = complete_chains()
    for ax, cls, name in ((axes[0], 0, "liver"), (axes[1], 1, "tumour")):
        for arm, (colour, ls) in STYLE.items():
            ys = []
            for c in chains:
                y, x = curve(LOGS / CURVE_LOGS[c][arm], cls)
                ys.append(y)
            ys = np.array(ys)
            x = x + (0 if arm == "base" else 150)
            label = {"base": "kernel 3 base", "continued": "continued kernel 3"}.get(arm, arm)
            ax.plot(x, ys.mean(0), color=colour, ls=ls, label=label)
            if len(ys) > 1:
                ax.fill_between(x, ys.min(0), ys.max(0), color=colour, alpha=0.15, lw=0)
        ax.axvline(150, color="0.6", lw=0.5)
        if cls == 0:
            ax.set_ylim(0.92, None)  # the first epochs fall below; the plateau is the question
        ax.set_ylabel(f"{name} pseudo-Dice")
        ax.grid(True, lw=0.3, color="0.85")
    axes[1].set_xlabel("epoch (continuations start from the base at 150)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=7)
    axes[0].text(0.01, 0.97, f"chains: {len(chains)}", transform=axes[0].transAxes,
                 va="top", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    print(f"wrote {OUT.name} from {len(chains)} chain(s)")


if __name__ == "__main__":
    main()
