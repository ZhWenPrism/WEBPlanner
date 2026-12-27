import pytest

pytest.importorskip("torch")

import torch
from torch import nn
from torch.utils.data import TensorDataset
from webplanner.segmentation.trainer import SegmentationTrainer, TrainerConfig

class Invalid(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.value = value
    def forward(self, x):
        return x.new_full((len(x), 2, *x.shape[2:]), self.value) + self.bias

@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_invalid_validation_logits_are_not_scored_as_background(value):
    trainer = SegmentationTrainer(TrainerConfig(n_classes=2, patch_size=(2,2,2),
        batch_size=1, val_iterations=1, device="cpu", amp=False, verbose=False), Invalid(value))
    data = TensorDataset(torch.zeros((1,1,2,2,2)), torch.ones((1,2,2,2), dtype=torch.long))
    with pytest.raises(ValueError, match="validation"):
        trainer.validate(data)
    assert trainer.history == [] and trainer.best_epoch == -1

def test_nonfinite_custom_validation_loss_is_rejected():
    trainer = SegmentationTrainer(TrainerConfig(n_classes=2, patch_size=(2,2,2),
        batch_size=1, val_iterations=1, device="cpu", amp=False, verbose=False), Invalid(0))
    class BadLoss(nn.Module):
        def forward(self, outputs, target):
            return outputs.new_tensor(float("nan"))
    trainer.loss = BadLoss()
    with pytest.raises(ValueError, match="validation loss"):
        trainer.validate(TensorDataset(torch.zeros((1,1,2,2,2)), torch.zeros((1,2,2,2),dtype=torch.long)))
