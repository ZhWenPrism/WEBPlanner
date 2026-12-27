import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from torch import nn

from webplanner.segmentation.inference import SlidingWindowPredictor


class Output(nn.Module):
    def __init__(self, channels=2, failure=None):
        super().__init__()
        self.channels, self.failure = channels, failure

    def forward(self, x):
        shape = (len(x), self.channels, *x.shape[2:])
        value = torch.zeros(shape, device=x.device)
        if self.failure == "overflow":
            return torch.full(shape, 1e300, dtype=torch.float64, device=x.device)
        if self.failure == "nan":
            value[..., 0, 0, 0] = float("nan")
        if self.failure == "grid":
            value = value[..., :1, :1, :1]
        if self.failure == "batch":
            value = value[:1]
        if self.failure == "empty":
            return []
        return value


@pytest.mark.parametrize("failure", ["nan", "grid", "batch", "empty", "overflow"])
def test_invalid_logits_cannot_become_a_background_segmentation(failure):
    predictor = SlidingWindowPredictor(Output(failure=failure), patch_size=(2, 2, 2),
                                        batch_size=2, mirror_axes=(), amp=False)
    with pytest.raises(ValueError, match="segmentation"):
        predictor.predict_probabilities(np.zeros((3, 2, 2), np.float32))


def test_one_class_member_cannot_broadcast_into_another_members_classes():
    predictor = SlidingWindowPredictor([Output(1), Output(2)], patch_size=(2, 2, 2),
                                        mirror_axes=(), amp=False)
    with pytest.raises(ValueError, match="same segmentation classes"):
        predictor.predict_probabilities(np.zeros((2, 2, 2), np.float32))


def test_valid_fold_outputs_keep_normalised_probabilities_with_mirroring():
    predictor = SlidingWindowPredictor([Output(2), Output(2)], patch_size=(2, 2, 2),
                                        batch_size=2, mirror_axes=(0, 2), amp=False)
    proba = predictor.predict_probabilities(np.zeros((3, 4, 2), np.float32))
    np.testing.assert_array_equal(proba, np.full((2, 3, 4, 2), .5, np.float32))


def test_changed_class_width_between_window_batches_is_rejected():
    class ChangedWidth(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return x.new_zeros((len(x), 2 if self.calls == 1 else 1, *x.shape[2:]))

    predictor = SlidingWindowPredictor(ChangedWidth(), patch_size=(2, 2, 2),
                                        batch_size=1, mirror_axes=(), amp=False)
    with pytest.raises(ValueError, match="same segmentation classes"):
        predictor.predict_probabilities(np.zeros((3, 2, 2), np.float32))
