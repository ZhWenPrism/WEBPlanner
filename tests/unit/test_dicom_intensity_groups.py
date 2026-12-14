from types import SimpleNamespace as NS
import numpy as np
import pytest
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from dicom_fixtures import enhanced
from test_dicom_geometry import _dataset, _ORIENTATION
from webplanner.data.dicom import _load_multiframe, load_3dra_series


@pytest.mark.parametrize("mode", ["shared", "per-frame", "legacy"])
def test_intensity_transforms_follow_their_frame_before_spatial_sorting(mode):
    ds = enhanced()
    ds.RescaleSlope, ds.RescaleIntercept = 10., 1000.
    if mode == "shared":
        ds.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence = [
            NS(RescaleSlope=2., RescaleIntercept=-10.)]
        expected = [-6, -4, -8]
    elif mode == "per-frame":
        for i, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
            frame.PixelValueTransformationSequence = [NS(RescaleSlope=i + 2, RescaleIntercept=10 * i)]
        expected = [16, 32, 2]
    else:
        expected = [1020, 1030, 1010]
    volume = _load_multiframe(ds)
    assert volume.array.dtype == np.float32
    np.testing.assert_array_equal(volume.array[:, 0, 0], expected)


def test_real_enhanced_file_applies_functional_group_transforms(tmp_path):
    path, uid = tmp_path / "enhanced.dcm", generate_uid()
    ds = _dataset(path, uid, [12, 10])
    ds.NumberOfFrames = 2
    shared = Dataset()
    orient = Dataset()
    orient.ImageOrientationPatient = _ORIENTATION
    shared.PlaneOrientationSequence = [orient]
    measure = Dataset()
    measure.PixelSpacing = [.7, .4]
    shared.PixelMeasuresSequence = [measure]
    ds.SharedFunctionalGroupsSequence = [shared]
    frames = []
    for x, slope, intercept in [(12, 2, 100), (10, 3, -5)]:
        frame, position, transform = Dataset(), Dataset(), Dataset()
        position.ImagePositionPatient = [x, 20, 30]
        transform.RescaleSlope, transform.RescaleIntercept = slope, intercept
        frame.PlanePositionSequence = [position]
        frame.PixelValueTransformationSequence = [transform]
        frames.append(frame)
    ds.PerFrameFunctionalGroupsSequence = frames
    ds.save_as(path)
    volume = load_3dra_series(tmp_path, uid)
    np.testing.assert_array_equal(volume.array[:, 0, 0], [25, 124])


def test_incomplete_transform_is_not_replaced_with_identity():
    ds = enhanced()
    ds.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence = [NS(RescaleSlope=2)]
    with pytest.raises(ValueError, match="slope and intercept"):
        _load_multiframe(ds)
