"""MedNeXt-B kernel 3, 150 epochs, seed 4: the base of a replicate chain.

The kernel placement comparison is repeated over independent chains. Each
chain starts from its own kernel 3 base, trained from a different seed, and
its UpKern and continued runs start from that base's final checkpoint (the
trainers ending in _from_s4). Within a chain every comparison is paired on
the same starting weights; across chains the bases differ, so the spread of
the paired differences measures how much a comparison varies between
independent trainings.

Seeding works as in the seed 1 and seed 2 trainers: numpy and torch are
reseeded after the parent constructor, before initialize() builds the
network, so the seed fixes the weight initialization. Data augmentation
workers seed themselves from the OS, so augmentation differs between runs
regardless. The seed and run lines are written when training starts, not
when a trained model is restored for inference.
"""
import numpy as np
import torch

from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import (
    nnUNetTrainerV2_MedNeXt_B_kernel3)

SEED = 4


class nnUNetTrainerV2_MedNeXt_B_k3_150ep_s4(nnUNetTrainerV2_MedNeXt_B_kernel3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_num_epochs = 150
        self.seed_used = SEED
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

    def initialize(self, training=True, force_load_plans=False):
        if training and not self.was_initialized:
            self.print_to_log_file(f"chain base: reseeded to {SEED}")
            self.print_to_log_file(f"run: trainer={type(self).__name__} seed={SEED}")
        super().initialize(training, force_load_plans)
