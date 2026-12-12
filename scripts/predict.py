"""Segment liver CT volumes with a trained checkpoint, and optionally score them.

Runs nnU-Net's own prediction path (nnunet_mednext.inference.predict, the code
behind `mednextv1_predict`) with the settings each training run used for its
validation: mirroring on, sliding-window step 0.5, Gaussian weighting, mixed
precision, and no post-processing (the reported scores are nnU-Net's
validation_raw). Besides the MedNeXt fork installed as the README describes,
only the checkpoint's two files are needed, the `.model` weights and the
`.model.pkl` beside it, as published on the release. nnU-Net finds a trainer
class only inside its own package, so this script links the trainers in
src/trainers/ into it first, as scripts/setup_vast.sh does.

nnU-Net expects a trained model inside its results tree, with a plans.pkl next
to the fold folder. This script builds that tree in a working folder under
--output: it links the weights, writes plans.pkl from the plans stored in the
.model.pkl, and copies the .model.pkl with its recorded output folder pointed
at the working folder, so restoring the trainer never touches the paths of the
machine it was trained on. The published files are not modified.

UpKern and continued checkpoints load without the kernel-3 checkpoint they
were trained from: restored for inference, those trainers build the network
but skip the training source (src/trainers/mednext_placement_base.py).

With --labels, the predictions are scored by nnU-Net's evaluator, the same
code that produced results/validation/*_summary.json. With --compare, each
case's Dice is checked against such a summary and the script exits 1 if any
class differs by more than --tolerance.

Usage:
  python scripts/predict.py --checkpoint DIR/<trainer>.model --input IMAGES_DIR
      --output OUT_DIR [--cases liver_101 liver_11 ...]
      [--labels LABELS_DIR [--compare results/validation/<trainer>_summary.json]
       [--tolerance 1e-3]]

IMAGES_DIR holds nnU-Net raw images named <case>_0000.nii.gz (for MSD Liver
after conversion, nnUNet_raw_data/Task003_Liver/imagesTr). --cases restricts
prediction to those case IDs.
"""
import argparse
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path

# nnU-Net loads checkpoints with a bare torch.load, which torch 2.6+ refuses for
# these files unless this is set; the files are this project's own checkpoints.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
TRAINERS = Path(__file__).resolve().parent.parent / "src" / "trainers"


def link_trainers():
    import nnunet_mednext
    dst = Path(nnunet_mednext.__path__[0]) / "training" / "network_training" / "MedNeXt"
    for f in TRAINERS.glob("*.py"):
        target = dst / f.name
        if not target.exists():
            target.symlink_to(f)


def build_model_folder(checkpoint: Path, work: Path):
    """nnU-Net's results layout for one fold, pointing at the given checkpoint."""
    pkl = Path(str(checkpoint) + ".pkl")
    if not checkpoint.is_file() or not pkl.is_file():
        sys.exit(f"need both {checkpoint} and {pkl}")
    info = pickle.load(open(pkl, "rb"))
    trainer = info["name"]
    model = work / trainer
    fold = model / "fold_0"
    fold.mkdir(parents=True, exist_ok=True)
    pickle.dump(info["plans"], open(model / "plans.pkl", "wb"))
    target = fold / "model_final_checkpoint.model"
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(checkpoint.resolve())
    init = list(info["init"])
    init[2] = str(model)  # the run's output folder; nnU-Net appends fold_0
    info["init"] = tuple(init)
    pickle.dump(info, open(fold / "model_final_checkpoint.model.pkl", "wb"))
    return trainer, model


def select_cases(folder: Path, cases, dest: Path, suffix):
    """A fresh folder of links to the chosen cases' files (all files if no cases)."""
    if not cases:
        return folder
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for c in cases:
        src = folder / f"{c}{suffix}"
        if not src.is_file():
            sys.exit(f"missing {src}")
        (dest / src.name).symlink_to(src.resolve())
    return dest


def per_case(summary_path: Path):
    d = json.load(open(summary_path))
    return {Path(str(c["reference"])).name: {k: v["Dice"] for k, v in c.items()
                                              if k.isdigit() and isinstance(v, dict)}
            for c in d["results"]["all"]}


def compare(scored: Path, reference: Path, tol: float):
    got, ref = per_case(scored), per_case(reference)
    worst, ok = {}, True
    print(f"\n{'case':<16}{'class':>6}{'reported':>12}{'now':>12}{'|diff|':>10}")
    for case in sorted(got):
        if case not in ref:
            sys.exit(f"{case} is not in {reference}")
        for cls, now in sorted(got[case].items()):
            was = ref[case].get(cls)
            was = float("nan") if was is None else was
            if math.isnan(was) and math.isnan(now):
                diff = 0.0
            elif math.isnan(was) or math.isnan(now):
                diff = math.inf  # defined in one run only
            else:
                diff = abs(now - was)
            worst[cls] = max(worst.get(cls, 0.0), diff)
            ok &= diff <= tol
            print(f"{case:<16}{cls:>6}{was:>12.6f}{now:>12.6f}{diff:>10.2e}")
    print("\nlargest |diff| per class: " +
          ", ".join(f"{c}: {v:.2e}" for c, v in sorted(worst.items())))
    print(f"{'PASS' if ok else 'FAIL'}: tolerance {tol:g}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    a = ap.parse_args()

    link_trainers()
    from nnunet_mednext.inference.predict import predict_from_folder
    from nnunet_mednext.evaluation.evaluator import evaluate_folder

    work = a.output / ".model"
    trainer, model = build_model_folder(a.checkpoint, work)
    images = select_cases(a.input, a.cases, work / "input", "_0000.nii.gz")
    pred = a.output / trainer
    if pred.exists():
        shutil.rmtree(pred)  # score only what this call predicts
    print(f"{trainer}: predicting {images} -> {pred}")
    predict_from_folder(str(model), str(images), str(pred), folds=[0], save_npz=False,
                        num_threads_preprocessing=2, num_threads_nifti_save=2,
                        lowres_segmentations=None, part_id=0, num_parts=1, tta=True,
                        mixed_precision=True, overwrite_existing=True, mode="normal",
                        overwrite_all_in_gpu=None, step_size=0.5,
                        checkpoint_name="model_final_checkpoint",
                        disable_postprocessing=True)
    if a.labels is None:
        return 0
    os.remove(pred / "plans.pkl")  # copied in by nnU-Net; not a prediction
    # nnU-Net's evaluator requires a prediction for every reference in the folder.
    labels = select_cases(a.labels, a.cases, work / "labels", ".nii.gz")
    evaluate_folder(str(labels), str(pred), (1, 2))
    print(f"scores: {pred / 'summary.json'}")
    if a.compare is None:
        return 0
    return 0 if compare(pred / "summary.json", a.compare, a.tolerance) else 1


if __name__ == "__main__":
    sys.exit(main())
