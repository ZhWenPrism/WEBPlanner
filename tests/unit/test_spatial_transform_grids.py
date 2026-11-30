import numpy as np
import pytest
from webplanner.data.transforms import SpatialTransform, Mirror, enlarged_size


@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 0), (2.5, 3, 3), (True, 3, 3)])
def test_patch_dimensions_cannot_be_truncated_or_change_rank(shape):
    for factory in (lambda: SpatialTransform(patch_size=shape), lambda: enlarged_size(shape)):
        with pytest.raises(ValueError, match="patch_size"):
            factory()


@pytest.mark.parametrize("order", [-1, 6, 1.5, True])
def test_invalid_spline_orders_fail_at_construction(order):
    with pytest.raises(ValueError, match="order_image"):
        SpatialTransform(order_image=order)


@pytest.mark.parametrize("axes", [(3,), (-1,), (0, 0), (1.5,), (True,)])
def test_invalid_mirror_axes_are_rejected(axes):
    with pytest.raises(ValueError, match="mirror axes"):
        Mirror(axes=axes)


@pytest.mark.parametrize("transform", [SpatialTransform(rotation_deg=None, scale_range=None), Mirror()])
def test_identity_paths_still_reject_misaligned_and_empty_grids(transform):
    with pytest.raises(ValueError, match="aligned"):
        transform(np.ones((3, 3, 3)), np.ones((2, 3, 3)), np.random.default_rng(2))
    with pytest.raises(ValueError, match="non-empty"):
        transform(np.empty((0, 3, 3)), None, np.random.default_rng(2))


def test_valid_channel_first_mirroring_preserves_label_alignment():
    image = np.arange(54).reshape(2, 3, 3, 3)
    label = image[0].copy()
    result, target = Mirror(axes=(1,), p_axis=1)(image, label, np.random.default_rng(2))
    np.testing.assert_array_equal(result, image[:, :, ::-1])
    np.testing.assert_array_equal(target, label[:, ::-1])
