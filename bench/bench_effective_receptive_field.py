"""Effective receptive field of each kernel placement, measured.

bench_receptive_field.py reports each placement's theoretical receptive field,
which counts how far information could travel. It is an upper bound and it weights every path
equally. The effective receptive field is what the network actually uses: it is
smaller, roughly Gaussian, and it does not have to agree with the count.

There is a specific reason to expect disagreement here, and it runs against the
result the theoretical figure supports. Uniform 5-5-5-5 places a kernel 5 at
stage 0, where the jump is 1, so it widens the field directly at input
resolution. The 3-5-5-7 placement buys its field in deep stages, where each
contribution is spread across the upsampling path and may be diluted. If that
dilution is strong enough, the dominance of 3-5-5-7 over 5-5-5-5 could weaken
or invert, and that dominance is the claim under test.

Method, the standard one: run a forward pass on an input that requires
gradient, backpropagate from a single centre voxel of the output, and read the
spatial extent of nonzero input gradient. Reported two ways:

  support   the full extent of any nonzero gradient, comparable to the
            theoretical bound
  mass      the width containing a fixed fraction of total gradient magnitude,
            which measures what the network weights

By default the weights are the initialization and the input is Gaussian noise
at patch 96: the architecture's reach, which is the right quantity for a design
question. Two further modes measure reach on real data, at the 128 cubed patch
the networks are trained on:

  --real            untrained networks on REAL_CASES, one patch per case
  --checkpoint F..  trained networks: nnU-Net .model files from the training
                    study, the placement read from the trainer name in each
                    .model.pkl, on the same patches

A real patch is the 128 cubed crop of a preprocessed validation volume centred
on the centroid of its foreground (liver and tumour labels, seg > 0),
zero-filled wherever the crop extends past the volume.
Each network reports mass90 and mass50 as mean and SD over the patches, so
initialized and trained reach are compared under one condition. Loading is
strict apart from the four deep-supervision heads, which inference does not
use: any other missing or unexpected weight, or a shape that does not match
the placement, is an error.

Usage:
  python bench_effective_receptive_field.py [--controls]
  python bench_effective_receptive_field.py --real [--controls] [--data-dir D] [--tag T]
  python bench_effective_receptive_field.py --checkpoint A.model [B.model ...] [--data-dir D] [--tag T]

--data-dir defaults to $nnUNet_preprocessed/Task003_Liver/nnUNetData_plans_v2.1_trgSp_1x1x1_stage1,
the 1 mm stage the networks are trained on (stage 0 is the 2.09 mm low-resolution stage).
"""
import argparse
import json
import os
import pickle
import re
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from benchenv import results_dir
from kernel_placement import set_stage_kernels, receptive_field

PLACEMENTS = {
    "3-3-3-3": [3, 3, 3, 3],
    "3-3-5-5": [3, 3, 5, 5],
    "3-5-5-7": [3, 5, 5, 7],
    "5-5-5-5": [5, 5, 5, 5],
}
# The theoretical receptive field of these placements is 151 to 371 voxels
# (results/effective_receptive_field.json), larger than the 96 cubed patch used
# here. Support is therefore clipped by the input and carries no information;
# the mass measures are what can actually be compared. See the clipping check
# in main().
# Early-placement controls, the deep placements mirrored (see
# bench_receptive_field.py). Appended after the study placements, so the
# networks built before them see the same random state as without --controls.
CONTROLS = {
    "5-5-3-3": [5, 5, 3, 3],
    "7-5-5-3": [7, 5, 5, 3],
}
PATCH = 96
MASS_FRACTIONS = (0.5, 0.9)
REAL_PATCH = 128
# The first 20 of the 27 fold 0 validation cases, in sorted order.
REAL_CASES = ["liver_101", "liver_11", "liver_112", "liver_115", "liver_12",
              "liver_120", "liver_128", "liver_17", "liver_19", "liver_24",
              "liver_25", "liver_27", "liver_3", "liver_38", "liver_40",
              "liver_41", "liver_42", "liver_44", "liver_5", "liver_51"]
DS_HEADS = ("out_1.", "out_2.", "out_3.", "out_4.")


def build(kernels):
    from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import (
        create_mednextv1_base)
    model = create_mednextv1_base(num_input_channels=1, num_classes=3,
                                  kernel_size=3, ds=False).cuda()
    changed = set_stage_kernels(model, kernels)
    uniform_baseline = list(kernels) == [3, 3, 3, 3]
    if changed == 0 and not uniform_baseline:
        raise RuntimeError(f"no kernels changed for {kernels}")
    return model.eval(), changed


def gradient_profile(model, patch=PATCH, x=None):
    """1D profile of input gradient magnitude about the centre voxel.

    x is the input (1, 1, D, H, W); Gaussian noise at patch cubed if None.
    """
    if x is None:
        x = torch.zeros(1, 1, patch, patch, patch, device="cuda", requires_grad=True)
        with torch.no_grad():
            x.normal_()
    else:
        x = x.detach().clone()
    x.requires_grad_(True)

    out = model(x)
    out = out[0] if isinstance(out, (list, tuple)) else out
    c = [d // 2 for d in out.shape[2:]]
    # Sum over channels at the centre voxel so the result is not specific to
    # one output class.
    out[0, :, c[0], c[1], c[2]].sum().backward()

    g = x.grad.detach().abs()[0, 0]
    # Collapse to one axis by summing the other two, giving the profile along z.
    prof = g.sum(dim=(1, 2))
    return prof.cpu(), g


def extent_from_profile(prof, fraction=None):
    """Width in voxels: full nonzero support, or the central mass fraction."""
    nz = (prof > 0).nonzero().flatten()
    if nz.numel() == 0:
        return 0
    if fraction is None:
        return int(nz[-1] - nz[0] + 1)
    total = prof.sum()
    if total <= 0:
        return 0
    centre = int(torch.argmax(prof))
    acc = prof[centre].clone()
    lo = hi = centre
    while acc < fraction * total and (lo > 0 or hi < len(prof) - 1):
        left = prof[lo - 1] if lo > 0 else torch.tensor(-1.0)
        right = prof[hi + 1] if hi < len(prof) - 1 else torch.tensor(-1.0)
        if right >= left:
            hi += 1
            acc = acc + prof[hi]
        else:
            lo -= 1
            acc = acc + prof[lo]
    return hi - lo + 1


def real_patches(data_dir, patch=REAL_PATCH):
    """One patch per REAL_CASES volume, centred on the liver and tumour centroid."""
    import numpy as np
    out = []
    for case in REAL_CASES:
        f = Path(data_dir) / f"{case}.npy"
        a = np.load(f, mmap_mode="r") if f.exists() else np.load(f.with_suffix(".npz"))["data"]
        img, seg = np.asarray(a[0], dtype=np.float32), np.asarray(a[-1])
        centre = np.argwhere(seg > 0).mean(0).round().astype(int)
        crop = np.zeros((patch,) * 3, dtype=np.float32)
        src, dst = [], []
        for c, n in zip(centre, img.shape):
            lo = c - patch // 2
            s0, s1 = max(lo, 0), min(lo + patch, n)
            src.append(slice(s0, s1))
            dst.append(slice(s0 - lo, s1 - lo))
        crop[tuple(dst)] = img[tuple(src)]
        out.append((case, centre.tolist(),
                    torch.from_numpy(crop)[None, None].cuda()))
        del a, img, seg
    return out


def checkpoint_kernels(path):
    """Trainer name and stage kernels of an nnU-Net MedNeXt checkpoint."""
    name = pickle.load(open(str(path) + ".pkl", "rb"))["name"]
    m = re.search(r"place_(\d)_(\d)_(\d)_(\d)", name)
    if m:
        return name, [int(k) for k in m.groups()]
    if "_MedNeXt_B_k3_" in name:
        return name, [3, 3, 3, 3]
    raise ValueError(f"{path}: {name} is not a MedNeXt-B training-study trainer")


def load_trained(path, kernels):
    model, changed = build(kernels)
    state = torch.load(path, map_location="cuda", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    stray = [k for k in unexpected if not k.startswith(DS_HEADS)]
    if missing or stray:
        raise RuntimeError(f"{path}: missing {missing}, unexpected {stray}")
    return model.eval(), changed


def measure_real(model, patches):
    per = []
    for case, centre, x in patches:
        prof, _ = gradient_profile(model, x=x)
        per.append({"case": case, "centre": centre,
                    "support": extent_from_profile(prof),
                    "mass90": extent_from_profile(prof, 0.9),
                    "mass50": extent_from_profile(prof, 0.5)})
        model.zero_grad(set_to_none=True)
    summary = {}
    for key in ("mass90", "mass50"):
        vals = [p[key] for p in per]
        summary[key] = {"mean": st.mean(vals), "sd": st.stdev(vals)}
    return per, summary


def main_real(args):
    """Reach on real patches: untrained placements, or trained checkpoints."""
    data_dir = args.data_dir or (Path(os.environ["nnUNet_preprocessed"]) / "Task003_Liver"
                                 / "nnUNetData_plans_v2.1_trgSp_1x1x1_stage1")
    patches = real_patches(data_dir)
    print(f"MedNeXt-B, {len(patches)} real patches at {REAL_PATCH}^3 from {data_dir}, "
          f"{torch.cuda.get_device_name(0)}\n")
    print(f"{'network':<62}{'mass90':>14}{'mass50':>14}")
    rows = []
    if args.checkpoint:
        nets = []
        for f in args.checkpoint:
            name, kernels = checkpoint_kernels(f)
            nets.append((name, kernels, "trained", lambda f=f, k=kernels: load_trained(f, k), f))
    else:
        torch.manual_seed(0)
        placements = {**PLACEMENTS, **(CONTROLS if args.controls else {})}
        nets = [(p, k, "initialized", lambda k=k: build(k), None) for p, k in placements.items()]
    for name, kernels, state, make, f in nets:
        model, changed = make()
        theo, _ = receptive_field(model, kernels)
        per, summary = measure_real(model, patches)
        rows.append({"network": name, "placement": "-".join(map(str, kernels)),
                     "kernels": kernels, "weights": state,
                     "checkpoint": Path(f).name if f else None,
                     "theoretical": theo, **summary, "patches": per,
                     "patch": REAL_PATCH, "layers_retuned": changed,
                     "gpu": torch.cuda.get_device_name(0)})
        print(f"{name:<62}"
              f"{summary['mass90']['mean']:>8.1f} ±{summary['mass90']['sd']:>4.1f}"
              f"{summary['mass50']['mean']:>8.1f} ±{summary['mass50']['sd']:>4.1f}")
        del model
        torch.cuda.empty_cache()
    kind = "trained" if args.checkpoint else "initialized"
    out = f"effective_receptive_field_real_{kind}{'_' + args.tag if args.tag else ''}.json"
    json.dump(rows, open(results_dir() / out, "w"), indent=1)
    print(f"\nwrote {results_dir() / out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--checkpoint", nargs="+")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    controls = args.controls
    if not torch.cuda.is_available():
        print("needs a CUDA device")
        return 1
    if args.real or args.checkpoint:
        return main_real(args)
    placements = {**PLACEMENTS, **(CONTROLS if controls else {})}
    torch.manual_seed(0)
    rows = []
    print(f"MedNeXt-B, patch {PATCH}^3, {torch.cuda.get_device_name(0)}")
    print("support is the full nonzero extent; mass50 and mass90 are the widths "
          "holding\nthat fraction of gradient magnitude\n")
    print(f"{'placement':<12}{'theoretical':>12}{'support':>9}{'mass90':>8}"
          f"{'mass50':>8}{'retuned':>9}")
    for name, kernels in placements.items():
        try:
            model, changed = build(kernels)
            theo, _ = receptive_field(model, kernels)
            prof, _ = gradient_profile(model)
            support = extent_from_profile(prof)
            m90 = extent_from_profile(prof, 0.9)
            m50 = extent_from_profile(prof, 0.5)
            rows.append({"placement": name, "kernels": kernels,
                         "theoretical": theo, "support": support,
                         "mass90": m90, "mass50": m50,
                         "layers_retuned": changed, "patch": PATCH,
                         "gpu": torch.cuda.get_device_name(0)})
            clipped = support >= PATCH
            print(f"{name:<12}{theo:>12}{support:>9}{m90:>8}{m50:>8}{changed:>9}"
                  f"{'  (support clipped)' if clipped else ''}")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            torch.cuda.empty_cache()
            print(f"{name:<12}  failed: {type(e).__name__}: {e}")

    if not rows:
        return 1
    out = ("effective_receptive_field_controls.json" if controls
           else "effective_receptive_field.json")
    json.dump(rows, open(results_dir() / out, "w"), indent=1)

    base = next(r for r in rows if r["placement"] == "3-3-3-3")
    print(f"\nrelative to {base['placement']}:")
    for r in rows:
        print(f"  {r['placement']:<10} theoretical "
              f"{r['theoretical']/base['theoretical']:5.2f}x   "
              f"support {r['support']/max(base['support'],1):5.2f}x   "
              f"mass90 {r['mass90']/max(base['mass90'],1):5.2f}x")

    # The claim under test: does 3-5-5-7 still beat 5-5-5-5 on reach?
    a = next((r for r in rows if r["placement"] == "3-5-5-7"), None)
    b = next((r for r in rows if r["placement"] == "5-5-5-5"), None)
    if a and b:
        print(f"\ndominance claim, 3-5-5-7 against 5-5-5-5 (training step cost "
              f"1.32x and 2.00x, results/receptive_field_cost.json):")
        clipped = any(r["support"] >= PATCH for r in rows)
        for key in ("theoretical", "support", "mass90", "mass50"):
            if key == "support" and clipped:
                print(f"  {key:<12} {a[key]:>5} vs {b[key]:>5}   "
                      f"UNINFORMATIVE, clipped at the patch boundary")
                continue
            holds = a[key] > b[key]
            print(f"  {key:<12} {a[key]:>5} vs {b[key]:>5}   "
                  f"{'HOLDS' if holds else 'DOES NOT HOLD'}")
        if clipped:
            print("\n  Support reaches the patch boundary, so the gradient reaches"
                  "\n  the whole input and that measure saturates and cannot rank"
                  "\n  placements. The theoretical field exceeds this patch, which"
                  "\n  makes it an unreachable bound here rather than merely a"
                  "\n  loose one. Compare the mass columns.")
        print("\n  Dominance requires more reach at lower cost. Cost is measured"
              "\n  by bench_receptive_field.py; if a reach column above does not"
              "\n  hold, the claim must be narrowed to the columns that do.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
