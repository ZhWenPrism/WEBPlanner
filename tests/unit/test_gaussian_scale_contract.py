import pytest

pytest.importorskip("torch")

import numpy as np
from webplanner.segmentation.inference import gaussian_importance_map, SlidingWindowPredictor
from torch import nn

@pytest.mark.parametrize("name", ["sigma_scale", "value_scale"])
@pytest.mark.parametrize("value", [0, -0.1, np.inf, np.nan, True, 1j, "1", None, [], np.array(1)])
def test_invalid_importance_scales_cannot_reach_window_aggregation(name, value):
    with pytest.raises(ValueError, match=name):
        gaussian_importance_map((2, 2, 2), **{name: value})

def test_predictor_rejects_an_undefined_gaussian():
    with pytest.raises(ValueError, match="sigma_scale"):
        SlidingWindowPredictor(nn.Identity(), patch_size=(2,2,2), sigma_scale=np.nan)

def test_anisotropic_gaussian_retains_symmetric_positive_weights():
    weights = gaussian_importance_map((3, 4, 5), sigma_scale=0.125, value_scale=7)
    assert weights.dtype == np.float32 and weights.max() == 7
    assert np.isfinite(weights).all() and (weights > 0).all()
    np.testing.assert_array_equal(weights, weights[::-1, ::-1, ::-1])
