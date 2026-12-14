from types import SimpleNamespace as NS
import numpy as np
import pytest

from dicom_fixtures import enhanced, stack_slice
from webplanner.data.dicom import _load_multiframe, _load_stack


@pytest.mark.parametrize("field,value", [
    ("NumberOfFrames", 2), ("NumberOfFrames", 0), ("Rows", 3), ("Columns", 3),
    ("SamplesPerPixel", 3),
    ("PerFrameFunctionalGroupsSequence", [NS()]),
    ("PerFrameFunctionalGroupsSequence", []),
    ("SharedFunctionalGroupsSequence", [NS(), NS()]),
])
def test_multiframe_metadata_cannot_drop_or_reinterpret_pixels(field, value):
    ds = enhanced()
    setattr(ds, field, value)
    with pytest.raises(ValueError, match="DICOM"):
        _load_multiframe(ds)


def test_classic_slice_dimensions_must_match_the_decoded_pixels():
    with pytest.raises(ValueError, match="DICOM"):
        _load_stack([stack_slice(0, Rows=3)])


def test_single_enhanced_frame_keeps_its_metadata():
    ds = enhanced([0])
    ds.pixel_array = ds.pixel_array[0]
    volume = _load_multiframe(ds)
    assert volume.shape == (1, 2, 2)
    assert volume.spacing == (1, .7, .4)
    assert volume.origin == (0, 20, 10)
