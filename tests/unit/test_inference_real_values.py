import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from torch import nn
from webplanner.segmentation.inference import SlidingWindowPredictor

class Logits(nn.Module):
    def __init__(self, complex_output=False):
        super().__init__()
        self.complex_output = complex_output
    def forward(self, x):
        out = torch.cat([x, -x], 1)
        return out.to(torch.complex64) + 1j if self.complex_output else out

@pytest.mark.parametrize("image", [np.ones((2,2,2), np.complex64)*(1+1j),
                                   np.full((2,2,2), "1")])
def test_nonreal_images_are_rejected_before_casting(image):
    predictor = SlidingWindowPredictor(Logits(), (2,2,2), mirror_axes=(), amp=False)
    with pytest.raises(ValueError, match="real"):
        predictor.predict_probabilities(image)

def test_complex_logits_cannot_silently_discard_the_imaginary_part():
    predictor = SlidingWindowPredictor(Logits(True), (2,2,2), mirror_axes=(), amp=False)
    with pytest.raises(ValueError, match="real"):
        predictor.predict_probabilities(np.ones((2,2,2), np.float32))

def test_real_integer_images_keep_the_float32_probability_contract():
    predictor = SlidingWindowPredictor(Logits(), (2,2,2), mirror_axes=(), amp=False)
    probability = predictor.predict_probabilities(np.zeros((2,2,2), np.int16))
    np.testing.assert_array_equal(probability, np.full((2,2,2,2), .5, np.float32))
