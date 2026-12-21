import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import TensorDataset

from webplanner.segmentation.trainer import SegmentationTrainer, TrainerConfig


class Logits(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, image):
        return torch.cat([image + self.bias, -image + self.bias], dim=1)


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_validation_mean_matches_all_patches_with_an_incomplete_batch(batch_size):
    config = TrainerConfig(n_classes=2, patch_size=(2, 2, 2), batch_size=batch_size,
                           val_iterations=3, weight_dice=0, weight_ce=1,
                           device="cpu", amp=False, augment=False, verbose=False)
    trainer = SegmentationTrainer(config, Logits())
    images = torch.tensor([0., 0., 6.])[:, None, None, None, None].expand(3, 1, 2, 2, 2)
    labels = torch.ones((3, 2, 2, 2), dtype=torch.long)
    loss, dice = trainer.validate(TensorDataset(images, labels))
    expected = nn.functional.cross_entropy(trainer.model(images), labels).item()
    assert loss == pytest.approx(expected, rel=1e-6)
    assert dice.shape == (1,) and np.isfinite(dice).all()
