"""Learning curves of the trained placement study (paper/figures/curves.pdf).

Reads nnU-Net's per-epoch "Average global foreground Dice" from each run's
training log. nnU-Net computes it on the validation patches sampled during
training, so it estimates, and does not equal, the full-volume Dice of the
final evaluation.

A base trains epochs 0 to 149. Its continued, UpKern and scratch runs number
their own epochs from 0 again; the continuations are drawn after the base, on
epochs 150 to 299. A resumed run's log repeats the epochs after its last save;
the last occurrence of each epoch is kept. Curves are 10-epoch moving averages.
Where a configuration has several chains, the line is their mean and the band
their range.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "logs"
OUT = Path(__file__).resolve().parent / "curves.pdf"

P = "nnUNetTrainerV2_MedNeXt_B_"
# Chain 1 logs carry their own file names; chains 2 and 3 use the trainer name.
CHAINS = {
    1: {"base": "train_k3_s1.log",
        "continued kernel 3": "train_place_3_3_3_3_continued.log",
        "3-5-5-7": "train_place_3_5_5_7.log",
        "5-5-5-5": "train_place_5_5_5_5.log"},
}
for c, s in ((2, 3), (3, 4)):
    CHAINS[c] = {"base": f"{P}k3_150ep_s{s}_training_log.txt",
                 "continued kernel 3": f"{P}place_3_3_3_3_continued_150ep_from_s{s}_training_log.txt",
                 "3-5-5-7": f"{P}place_3_5_5_7_150ep_from_s{s}_training_log.txt",
                 "5-5-5-5": f"{P}place_5_5_5_5_150ep_from_s{s}_training_log.txt"}

STYLE = {  # colour-blind-safe (Okabe-Ito), distinct line styles for greyscale
    "base": ("#000000", "-"),
    "continued kernel 3": ("#0072B2", "-"),
    "3-5-5-7": ("#D55E00", "--"),
    "5-5-5-5": ("#009E73", ":"),
}
EPOCH = re.compile(r"^epoch:\s+(\d+)\s*$")
DICE = re.compile(r"Average global foreground Dice: \[(.*)\]")


def dice_by_epoch(path):
    """{epoch: (liver, tumour)}, keeping the last occurrence of each epoch."""
    out, epoch = {}, None
    for line in path.read_text().splitlines():
        m = EPOCH.match(line)
        if m:
            epoch = int(m.group(1))
            continue
        m = DICE.search(line)
        if m and epoch is not None:
            vals = [float(v) for v in re.findall(r"(\d+\.\d+)", m.group(1))]
            out[epoch] = tuple(vals[:2])
    return out


def curve(path, cls):
    d = dice_by_epoch(path)
    if sorted(d) != list(range(150)):
        raise SystemExit(f"{path.name}: epochs {min(d)} to {max(d)}, {len(d)} of 150")
    y = np.array([d[e][cls] for e in range(150)])
    k = 10
    return np.convolve(y, np.ones(k) / k, mode="valid"), np.arange(k - 1, 150)


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    chains = [c for c, runs in CHAINS.items() if all((LOGS / f).is_file() for f in runs.values())]
    for ax, cls, name in ((axes[0], 0, "liver"), (axes[1], 1, "tumour")):
        for arm, (colour, ls) in STYLE.items():
            ys = []
            for c in chains:
                y, x = curve(LOGS / CHAINS[c][arm], cls)
                ys.append(y)
            ys = np.array(ys)
            x = x + (0 if arm == "base" else 150)
            label = "kernel 3 base" if arm == "base" else arm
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
    print(f"wrote {OUT.relative_to(ROOT)} from {len(chains)} chain(s)")


if __name__ == "__main__":
    main()
