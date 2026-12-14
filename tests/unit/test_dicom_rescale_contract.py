from types import SimpleNamespace as NS
import numpy as np
import pytest

from webplanner.data.dicom import _rescale


def test_explicit_zero_slope_is_not_replaced_by_one():
    result = _rescale(NS(RescaleSlope=0, RescaleIntercept=7), np.array([[1, 2]], np.uint16))
    np.testing.assert_array_equal(result, [[7, 7]])
    assert result.dtype == np.float32


@pytest.mark.parametrize("array,parameters", [
    (np.array([[np.nan]]), {}),
    (np.array([[np.inf]]), {}),
    (np.array([[1 + 2j]]), {}),
    (np.array([[1]]), {"RescaleSlope": np.inf}),
    (np.array([[1]]), {"RescaleIntercept": np.nan}),
    (np.array([[1000]]), {"RescaleSlope": 1e38}),
])
def test_rescaling_rejects_nonfinite_or_lossy_results(array, parameters):
    with pytest.raises(ValueError, match="DICOM"):
        _rescale(NS(**parameters), array)


def test_large_intermediate_values_can_cancel_to_a_representable_result():
    pixels = np.array([[65535]], np.uint16)
    slope, intercept = 1e35, -6.5535e39 + 1e32
    expected = (pixels.astype(np.float64) * slope + intercept).astype(np.float32)
    np.testing.assert_array_equal(_rescale(NS(RescaleSlope=slope, RescaleIntercept=intercept), pixels), expected)
    np.testing.assert_array_equal(pixels, [[65535]])
