import numpy as np
import pytest

from dicom_fixtures import stack_slice
from webplanner.data.dicom import _load_stack


@pytest.mark.parametrize("change", [
    {"ImageOrientationPatient": [1, 0, 0, 0, 0, 1]},
    {"ImageOrientationPatient": [2, 0, 0, 0, 1, 0]},
    {"ImageOrientationPatient": [1, 0, 0, 1, 0, 0]},
    {"PixelSpacing": [.8, .4]},
    {"ImagePositionPatient": [10.2, 20, 1]},
    {"ImagePositionPatient": [10, 20, 0]},
])
def test_stack_rejects_planes_that_do_not_share_a_regular_grid(change):
    with pytest.raises(ValueError, match="DICOM"):
        _load_stack([stack_slice(0), stack_slice(1, **change), stack_slice(2)])


def test_stack_rejects_irregular_slice_gaps():
    with pytest.raises(ValueError, match="regularly spaced"):
        _load_stack([stack_slice(0), stack_slice(1), stack_slice(3)])


def test_valid_oblique_stack_keeps_pixel_order_and_geometry():
    orientation = [0, 1, 0, 0, 0, 1]
    slices = [stack_slice(0, value=x, ImageOrientationPatient=orientation,
                          ImagePositionPatient=[x, 20, 30]) for x in (12, 10, 11)]
    volume = _load_stack(slices)
    assert volume.spacing == (1, .7, .4)
    assert volume.origin == (30, 20, 10)
    np.testing.assert_array_equal(volume.array[:, 0, 0], [10, 11, 12])


@pytest.mark.parametrize("orientation", [[.7071, .7071, 0, 0, 0, 1], [1, 0, 0, .00003, 1, 0]])
def test_rounded_direction_cosines_keep_a_regular_oblique_grid(orientation):
    row, column = np.asarray(orientation[:3], float), np.asarray(orientation[3:], float)
    row /= np.linalg.norm(row)
    column -= (column @ row) * row
    column /= np.linalg.norm(column)
    normal = np.cross(row, column)
    slices = [stack_slice(0, ImageOrientationPatient=orientation,
                          ImagePositionPatient=np.array([10, 20, 30]) + distance * normal)
              for distance in (200, 0, 100)]
    volume = _load_stack(slices)
    np.testing.assert_allclose(volume.spacing, [100, .7, .4], rtol=0, atol=1e-8)
    direction = np.asarray(volume.direction).reshape(3, 3)
    np.testing.assert_allclose(direction.T @ direction, np.eye(3), rtol=0, atol=1e-12)
