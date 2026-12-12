"""Base trainer for the kernel-placement study.

Subclasses set KERNELS, one entry per resolution level. Each entry sets the
depthwise kernel of every block at that width (encoder blocks, the downsampling
convolution and decoder blocks), and the last entry also covers the bottleneck.
The network is built at kernel 3, the depthwise convolutions are reassigned per
level, and unless a subclass sets UPKERN = False the weights are initialized
from a trained kernel-3 checkpoint by UpKern.

Why UpKern rather than training from scratch: MedNeXt's paper reports that
large kernel MedNeXts trained from scratch fail to perform, scoring 84.03 on
BTCV against 84.23 with UpKern, and without it the kernel 5 model scores 84.03
against 84.01 at kernel 3. Training these placements from scratch
would risk measuring an optimization failure and reporting it as evidence that
receptive field does not help, which is the wrong conclusion from the right
number.

The UpKern source is the final checkpoint of a trained kernel-3 run, so no
training is spent solely on initialization.

The source is found one of two ways:

  BASE_TRAINER set   the replicate chains. The source is that trainer's final
                     checkpoint at its standard nnU-Net output path on the same
                     machine, so a run can only ever start from its own chain's
                     base. MEDNEXT_UPKERN_SOURCE may be left unset; if it is set
                     to any other file the run refuses to start. The source path
                     and its sha256 are logged.
  BASE_TRAINER None  the first chain, as originally run: MEDNEXT_UPKERN_SOURCE
                     names the source checkpoint (the seed 1 kernel-3 run).

Either way the trainer refuses to run without its source rather than silently
falling back to random initialization, since that fallback would produce
exactly the misleading null described above.

Restoring a trained model for inference or re-evaluation (initialize with
training=False) builds the placement's network but does not load the source:
the restored checkpoint overwrites every weight, so the source is not needed
and need not exist on the machine.
"""
import hashlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kernel_placement import set_stage_kernels, receptive_field

from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import (
    nnUNetTrainerV2_MedNeXt_B_kernel3)
from nnunet_mednext.run.load_weights import upkern_load_weights


class MedNeXtPlacementTrainer(nnUNetTrainerV2_MedNeXt_B_kernel3):
    """MedNeXt-B with per-level depthwise kernels, UpKern initialized by default."""

    KERNELS = [3, 3, 3, 3]
    # UpKern is the default because MedNeXt reports large kernels failing from
    # scratch. A subclass may set this False, deliberately, to test whether
    # that holds when large kernels are confined to deep stages. The refusal
    # below guards against falling back to scratch by accident, not on purpose.
    UPKERN = True
    # Only meaningful at 3-3-3-3: start from the trained kernel 3 network
    # instead of leaving it randomly initialized. The control for UpKern's
    # extra training.
    CONTINUE = False
    # Name of the kernel-3 trainer whose final checkpoint is this run's source.
    BASE_TRAINER = None

    def initialize(self, training=True, force_load_plans=False):
        self._for_training = training
        super().initialize(training, force_load_plans)

    def _bound_source(self):
        """The base trainer's final checkpoint, next to this run's own output."""
        fold_dir = Path(self.output_folder)
        run_dir = fold_dir.parent
        plans = run_dir.name.split("__", 1)[1]
        return (run_dir.parent / f"{self.BASE_TRAINER}__{plans}" / fold_dir.name
                / "model_final_checkpoint.model")

    def _upkern_source(self):
        if self.BASE_TRAINER is not None:
            src = self._bound_source()
            env = os.environ.get("MEDNEXT_UPKERN_SOURCE")
            if env and Path(env).resolve() != src.resolve():
                raise RuntimeError(
                    f"MEDNEXT_UPKERN_SOURCE is {env}, but this trainer starts "
                    f"only from its own base, {src}. Unset the variable.")
            if not src.exists():
                raise RuntimeError(
                    f"base checkpoint {src} is missing; train {self.BASE_TRAINER} first")
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            self.print_to_log_file(
                f"run: trainer={type(self).__name__} source={src} sha256={sha}")
            return str(src)

        src = os.environ.get("MEDNEXT_UPKERN_SOURCE")
        if not src or not Path(src).exists():
            raise RuntimeError(
                "MEDNEXT_UPKERN_SOURCE is unset or missing. Large kernel MedNeXt "
                "trained from scratch is reported by its authors to perform no "
                "better than small kernels, so a run without UpKern would measure "
                "an optimization failure rather than the effect of receptive "
                "field. Point it at the trained kernel-3 checkpoint.")
        return src

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_num_epochs = 150

    def initialize_network(self):
        # Builds MedNeXt-B at kernel 3.
        super().initialize_network()

        if list(self.KERNELS) == [3, 3, 3, 3]:
            if not self.CONTINUE:
                self.print_to_log_file("placement 3-3-3-3, network left unchanged")
                return
            # UpKern from kernel 3 into kernel 3 is a plain weight copy, so
            # this is the UpKern protocol with nothing enlarged: same source,
            # same fresh optimizer and learning rate schedule, same total
            # training. Whatever UpKern placements gain over the baseline
            # beyond what this gains is attributable to the kernels.
            if not getattr(self, "_for_training", True):
                self.print_to_log_file(
                    "placement 3-3-3-3 continued, restored: training source not loaded")
                return
            src = self._upkern_source()
            state = torch.load(src, map_location="cpu", weights_only=False)
            self.network.load_state_dict(state["state_dict"])
            self.print_to_log_file(f"placement 3-3-3-3, continued from {src}")
            return

        # Keep an untouched kernel-3 copy to serve as the UpKern source shape,
        # then retune the live network to the target placement.
        import copy
        reference = copy.deepcopy(self.network)

        changed = set_stage_kernels(self.network, self.KERNELS)
        if changed == 0:
            raise RuntimeError(
                f"no depthwise kernels changed for {self.KERNELS}; this network "
                "is identical to the baseline and the comparison would be empty")
        self.network.cuda()

        rf, counts = receptive_field(self.network, self.KERNELS)
        self.print_to_log_file(
            f"placement {'-'.join(map(str, self.KERNELS))}: retuned {changed} "
            f"depthwise layers, blocks per stage {counts}, receptive field {rf} voxels")

        if not getattr(self, "_for_training", True):
            self.print_to_log_file(
                f"placement {'-'.join(map(str, self.KERNELS))}, restored: training "
                "source not loaded")
            return

        if not self.UPKERN:
            self.print_to_log_file(
                f"placement {'-'.join(map(str, self.KERNELS))}: trained FROM SCRATCH "
                "by design (UPKERN = False), the training strategy ablation")
            return

        src = self._upkern_source()
        state = torch.load(src, map_location="cpu", weights_only=False)
        reference.load_state_dict(state["state_dict"])
        self.network = upkern_load_weights(self.network, reference.cuda())
        self.print_to_log_file(f"UpKern initialized from {src}")
