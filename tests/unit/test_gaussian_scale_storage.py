import numpy as np
import pytest

pytest.importorskip("torch")
from webplanner.segmentation.inference import gaussian_importance_map

@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_unrepresentable_scales_fail_before_constructing_the_weight_map(scale):
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        with pytest.raises(ValueError, match="value_scale"):
            gaussian_importance_map((2, 2, 2), value_scale=scale)

@pytest.mark.parametrize("scale", [1e-20, 1e20])
def test_representable_scales_keep_positive_finite_float32_weights(scale):
    weights=gaussian_importance_map((3, 4, 5), value_scale=scale)
    assert weights.dtype == np.float32
    assert np.isfinite(weights).all() and (weights > 0).all()
    assert weights.max() == np.float32(scale)
