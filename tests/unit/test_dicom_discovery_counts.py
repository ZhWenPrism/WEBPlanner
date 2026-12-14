from types import SimpleNamespace as NS
import pytest

from webplanner.data import dicom


@pytest.mark.parametrize("changes", [
    {"NumberOfFrames": "broken"}, {"NumberOfFrames": 0}, {"NumberOfFrames": -1},
    {"Rows": "broken"}, {"Rows": -2}, {"Columns": 0},
])
def test_invalid_image_headers_do_not_break_other_series(tmp_path, monkeypatch, changes):
    bad = dict(SeriesInstanceUID="1.2.3", Rows=2, Columns=2, NumberOfFrames=5)
    bad.update(changes)
    records = {"bad.dcm": NS(**bad),
               "good.dcm": NS(SeriesInstanceUID="1.2.4", Rows=2, Columns=2, NumberOfFrames=5)}
    for name in records:
        (tmp_path / name).touch()
    monkeypatch.setattr(dicom, "_read", lambda path, **kwargs: records[path.name])
    series = dicom.list_series(tmp_path)
    assert len(series) == 1
    assert series[0].series_uid == "1.2.4"
    assert dicom.find_3dra_series(tmp_path, min_slices=1) == "1.2.4"
