import numpy as np
import pytest
from webplanner.data.transforms import SpatialTransform, GaussianNoise, GaussianBlur, BrightnessContrast, Gamma, enlarged_size


@pytest.mark.parametrize("factory", [lambda: SpatialTransform(scale_range=(0, 1)),
    lambda: SpatialTransform(scale_range=(2, 1)), lambda: SpatialTransform(rotation_deg=-20),
    lambda: SpatialTransform(elastic_alpha=(-1, 2)), lambda: GaussianNoise(variance=(-1, 1)),
    lambda: GaussianBlur(sigma=(np.nan, 1)), lambda: BrightnessContrast(contrast=(-1, 1)),
    lambda: BrightnessContrast(brightness=(2, 1)), lambda: Gamma(gamma_range=(0, 2)),
    lambda: enlarged_size((3, 3, 3), scale_range=(0, 1))])
def test_invalid_ranges_fail_before_sampling(factory):
    with pytest.raises(ValueError, match="range"):
        factory()


def test_zero_noise_and_blur_ranges_remain_valid_identity_transforms():
    image = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    label = np.ones(image.shape, np.uint8)
    for transform in (GaussianNoise((0, 0), p=1), GaussianBlur((0, 0), p=1), Gamma((1, 1), p=1)):
        result, target = transform(image, label, np.random.default_rng(7))
        np.testing.assert_allclose(result, image, atol=1e-5)
        assert target is label
