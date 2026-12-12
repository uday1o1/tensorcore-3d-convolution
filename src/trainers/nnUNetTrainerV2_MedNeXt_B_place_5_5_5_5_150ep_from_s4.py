"""MedNeXt-B, placement 5-5-5-5, UpKern initialized, 150 epochs, in the seed 4 chain.

Identical to the first chain's trainer of the same placement, except that its
source is bound to this chain's base, nnUNetTrainerV2_MedNeXt_B_k3_150ep_s4
(see mednext_placement_base for how the binding is enforced).
"""
import sys
from pathlib import Path

# nnU-Net imports trainers as modules of its own package, so a sibling file is
# not importable by bare name. Resolve this file (following the symlink the
# setup script installs) and put its real directory on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mednext_placement_base import MedNeXtPlacementTrainer  # noqa: E402


class nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s4(MedNeXtPlacementTrainer):
    KERNELS = [5, 5, 5, 5]
    BASE_TRAINER = "nnUNetTrainerV2_MedNeXt_B_k3_150ep_s4"
