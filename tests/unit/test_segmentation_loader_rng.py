import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import TensorDataset

from webplanner.data.dataset import PatchDataset, infinite_loader
from webplanner.segmentation.trainer import SegmentationTrainer, TrainerConfig


def test_patch_loader_does_not_advance_model_random_stream():
    data = PatchDataset([(np.ones((4, 4, 4)), np.zeros((4, 4, 4)))],
                        patch_size=2, seed=17)
    torch.manual_seed(19)
    before = torch.get_rng_state().clone()
    first = next(infinite_loader(data, 2, seed=31))
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
    second = next(infinite_loader(data, 2, seed=31))
    for actual, expected in zip(first, second):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_validation_does_not_advance_model_random_stream():
    trainer = SegmentationTrainer(TrainerConfig(
        n_classes=2, batch_size=1, val_iterations=2, patch_size=(2, 2, 2),
        device="cpu", amp=False, augment=False, verbose=False), nn.Conv3d(1, 2, 1))
    dataset = TensorDataset(torch.ones(2, 1, 2, 2, 2), torch.zeros(2, 2, 2, 2, dtype=torch.long))
    before = torch.get_rng_state().clone()
    trainer.validate(dataset)
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
