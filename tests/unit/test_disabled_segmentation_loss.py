import pytest

pytest.importorskip("torch")

import torch
from webplanner.segmentation.losses import DiceCELoss, DeepSupervisionLoss

@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("value", [0., float("nan")])
def test_disabled_loss_backpropagates_zero_without_reading_logits(deep, value):
    logits = torch.full((1,2,2,2,2), value, requires_grad=True)
    target = torch.zeros((1,2,2,2), dtype=torch.long)
    base = DiceCELoss(weight_dice=0, weight_ce=0)
    loss = DeepSupervisionLoss(base)([logits, logits], target) if deep else base(logits, target)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
