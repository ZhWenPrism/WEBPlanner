import numpy as np
import pytest
from webplanner.ranking.image_score import sac_descriptors


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_singleton_axis_has_zero_gradient_in_that_direction(axis):
    shape = [4, 4, 4]
    shape[axis] = 1
    coords = np.indices(shape)
    active = [i for i in range(3) if i != axis]
    image = 100. + coords[active[0]] + 2 * coords[active[1]]
    descriptors = sac_descriptors(image, np.ones(shape, dtype=np.uint8))
    assert np.isfinite(list(descriptors.values())).all()
    assert descriptors["boundary_gradient"] == pytest.approx(np.sqrt(5.) / np.median(image))
