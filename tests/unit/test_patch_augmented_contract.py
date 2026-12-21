import numpy as np
import pytest

from webplanner.data.dataset import PatchDataset


@pytest.mark.parametrize("value", [1.5, -1, np.nan, np.inf, 2 ** 63])
def test_invalid_transformed_labels_are_rejected_before_cast(value):
    def transform(image, label, rng):
        return image, np.full(label.shape, value)

    data = PatchDataset([(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))],
                        patch_size=4, transform=transform)
    with pytest.raises(ValueError, match="integer class IDs"):
        data.sample(0)


@pytest.mark.parametrize("mode", ["shape", "none", "nonfinite", "complex"])
def test_invalid_transformed_image_or_grid_is_rejected(mode):
    def transform(image, label, rng):
        if mode == "shape":
            return image, label[:-1]
        if mode == "none":
            return image, None
        if mode == "nonfinite":
            image.flat[0] = np.inf
        else:
            image = image.astype(complex) + 1j
        return image, label

    data = PatchDataset([(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))],
                        patch_size=4, transform=transform)
    with pytest.raises(ValueError, match="transformed"):
        data.sample(0)


def test_valid_transformed_large_label_ids_are_preserved():
    data = PatchDataset([(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))],
                        patch_size=4, transform=lambda x, y, rng: (x, y.astype(np.int64) + 256))
    assert data.sample(0)[1].dtype == np.int64
    np.testing.assert_array_equal(data.sample(0)[1], 256)
