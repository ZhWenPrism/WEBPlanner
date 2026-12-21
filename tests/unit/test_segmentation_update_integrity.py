import pytest

torch = pytest.importorskip("torch")
from torch import nn

from webplanner.segmentation.trainer import SegmentationTrainer, TrainerConfig


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("nan"))


class BrokenLoss(nn.Module):
    def __init__(self, bad_gradient):
        super().__init__()
        self.bad_gradient = bad_gradient

    def forward(self, output, target):
        value = output.mean()
        return BadGradient.apply(value) if self.bad_gradient else value * float("nan")


@pytest.mark.parametrize("bad_gradient", [False, True])
def test_invalid_updates_preserve_parameters_and_optimizer_state(bad_gradient):
    trainer = SegmentationTrainer(TrainerConfig(
        n_classes=2, patch_size=(2, 2, 2), device="cpu", amp=False,
        augment=False, verbose=False), nn.Conv3d(1, 2, 1))
    trainer.loss = BrokenLoss(bad_gradient)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        trainer.train_step(torch.ones(1, 1, 2, 2, 2), torch.zeros(1, 2, 2, 2, dtype=torch.long))
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert not trainer.optimizer.state


def test_finite_update_still_changes_parameters():
    trainer = SegmentationTrainer(TrainerConfig(
        n_classes=2, patch_size=(2, 2, 2), device="cpu", amp=False,
        augment=False, verbose=False), nn.Conv3d(1, 2, 1))
    before = trainer.model.weight.detach().clone()
    value = trainer.train_step(torch.ones(1, 1, 2, 2, 2), torch.zeros(1, 2, 2, 2, dtype=torch.long))
    assert torch.isfinite(torch.tensor(value))
    assert not torch.equal(trainer.model.weight, before)
