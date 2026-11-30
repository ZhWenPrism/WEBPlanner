import numpy as np
import pytest
from webplanner.segmentation.postprocess import postprocess


@pytest.mark.parametrize("threshold", [-1, np.nan, np.inf, -np.inf])
def test_invalid_volume_thresholds_cannot_silently_disable_cleanup(threshold):
    with pytest.raises(ValueError, match="min_vessel_mm3"):
        postprocess(np.zeros((3, 3, 3), np.uint8), min_vessel_mm3=threshold)


@pytest.mark.parametrize("connectivity", [True, 1.0, 0, 4])
def test_connectivity_requires_an_integer_neighbourhood(connectivity):
    with pytest.raises(ValueError, match="connectivity"):
        postprocess(np.zeros((3, 3, 3), np.uint8), connectivity=connectivity)


def test_zero_disables_vessel_removal_and_positive_threshold_removes_an_island():
    labels = np.zeros((4, 4, 4), np.uint8)
    labels[0, 0, 0] = 2
    np.testing.assert_array_equal(postprocess(labels, min_vessel_mm3=0), labels)
    assert postprocess(labels, min_vessel_mm3=2)[0, 0, 0] == 0
