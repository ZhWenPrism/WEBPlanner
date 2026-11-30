import numpy as np
import pytest
from scipy import ndimage as ndi
from webplanner.data.transforms import GaussianNoise, GaussianBlur, BrightnessContrast, Gamma


@pytest.mark.parametrize("transform", [GaussianNoise((.25, .25), p=1), GaussianBlur((.7, .7), p=1),
    BrightnessContrast(brightness=(1.5, 1.5), p_brightness=1, p_contrast=0),
    Gamma((2, 2), retain_stats=False, p=1)])
def test_integer_images_keep_fractional_augmented_intensities(transform):
    image = np.tile(np.array([0, 1, 2], np.int16), (3, 3, 1))
    label = np.ones(image.shape, np.uint8)
    actual, target = transform(image, label, np.random.default_rng(11))
    expected, _ = transform(image.astype(np.float32), label, np.random.default_rng(11))
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert np.any(actual != np.floor(actual)) and target is label


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_existing_floating_blur_keeps_dtype_and_numerical_values(dtype):
    image = np.arange(27, dtype=dtype).reshape(3, 3, 3)
    actual, _ = GaussianBlur((.7, .7), p=1)(image, None, np.random.default_rng(1))
    assert actual.dtype == image.dtype
    np.testing.assert_array_equal(actual, ndi.gaussian_filter(image, [.7] * 3))
