import numpy as np
import pytest
from webplanner.data.transforms import Transform, SpatialTransform, Mirror, BrightnessContrast


@pytest.mark.parametrize("factory", [lambda p: Transform(p),
    lambda p: SpatialTransform(p_rotation=p), lambda p: SpatialTransform(p_scale=p),
    lambda p: SpatialTransform(p_elastic=p), lambda p: Mirror(p_axis=p),
    lambda p: BrightnessContrast(p_brightness=p), lambda p: BrightnessContrast(p_contrast=p)])
@pytest.mark.parametrize("value", [-.1, 1.1, np.nan, np.inf])
def test_invalid_probabilities_fail_at_construction(factory, value):
    with pytest.raises(ValueError, match="finite and in"):
        factory(value)


def test_zero_and_one_keep_skip_and_apply_behavior():
    image = np.arange(8).reshape(2, 2, 2)
    label = image.copy()
    skipped = Mirror(axes=(0,), p=0)(image, label, np.random.default_rng(3))
    assert skipped[0] is image and skipped[1] is label
    mirrored = Mirror(axes=(0,), p_axis=1)(image, label, np.random.default_rng(3))
    np.testing.assert_array_equal(mirrored[0], image[::-1])
    np.testing.assert_array_equal(mirrored[1], label[::-1])
