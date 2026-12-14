from types import SimpleNamespace as NS
import numpy as np
import pytest

from dicom_fixtures import enhanced
from webplanner.data.dicom import _load_multiframe


def per_frame_geometry():
    ds = enhanced()
    ds.SharedFunctionalGroupsSequence = [NS()]
    for frame in ds.PerFrameFunctionalGroupsSequence:
        frame.PlaneOrientationSequence = [NS(ImageOrientationPatient=[0, 1, 0, 0, 0, 1])]
        frame.PixelMeasuresSequence = [NS(PixelSpacing=[.7, .4], SliceThickness=1)]
        x = frame.PlanePositionSequence[0].ImagePositionPatient[2]
        frame.PlanePositionSequence[0].ImagePositionPatient = [x, 20, 30]
    return ds


def test_per_frame_geometry_preserves_oblique_axes_and_sorted_pixels():
    volume = _load_multiframe(per_frame_geometry())
    assert volume.spacing == (1, .7, .4)
    assert volume.origin == (30, 20, 0)
    assert volume.direction == (0, 0, 1, 1, 0, 0, 0, 1, 0)
    np.testing.assert_array_equal(volume.array[:, 0, 0], [2, 3, 1])


@pytest.mark.parametrize("field", ["spacing", "orientation", "position"])
def test_inconsistent_per_frame_geometry_is_not_silently_flattened(field):
    ds = per_frame_geometry()
    frame = ds.PerFrameFunctionalGroupsSequence[1]
    if field == "spacing":
        frame.PixelMeasuresSequence[0].PixelSpacing = [.8, .4]
    elif field == "orientation":
        frame.PlaneOrientationSequence[0].ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    else:
        del frame.PlanePositionSequence
    with pytest.raises(ValueError, match="DICOM"):
        _load_multiframe(ds)


def test_enhanced_grid_rejects_missing_slices_and_in_plane_drift():
    for positions in ([0, 1, 3], [0, 1, 1]):
        with pytest.raises(ValueError, match="DICOM"):
            _load_multiframe(enhanced(positions))
    ds = enhanced()
    ds.PerFrameFunctionalGroupsSequence[0].PlanePositionSequence[0].ImagePositionPatient[0] += .2
    with pytest.raises(ValueError, match="DICOM"):
        _load_multiframe(ds)
