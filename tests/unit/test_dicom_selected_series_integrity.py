from types import SimpleNamespace as NS
import pytest

from dicom_fixtures import stack_slice
from webplanner.data import dicom


def folder(tmp_path, monkeypatch, rows, automatic=False, same_series=True, non_image=False):
    records = {}
    for index in range(64 if automatic else 1):
        name = f"valid-{index:03d}.dcm"
        (tmp_path / name).touch()
        ds = stack_slice(index)
        ds.SeriesInstanceUID, ds.SeriesDescription = "1.2.3", "3DRA"
        records[name] = ds
    (tmp_path / "invalid.dcm").touch()
    attributes = dict(SeriesInstanceUID="1.2.3" if same_series else "1.2.4")
    if not non_image:
        attributes.update(Rows=rows, Columns=2, NumberOfFrames=1)
    records["invalid.dcm"] = NS(**attributes)
    monkeypatch.setattr(dicom, "_read", lambda path, **kwargs: records[path.name])


@pytest.mark.parametrize("rows", [0, -1, "broken"])
@pytest.mark.parametrize("automatic", [False, True])
def test_selected_series_cannot_silently_lose_a_malformed_slice(tmp_path, monkeypatch, rows, automatic):
    folder(tmp_path, monkeypatch, rows, automatic=automatic)
    assert len(dicom.list_series(tmp_path)) == 1
    with pytest.raises(ValueError, match="selected DICOM image series"):
        dicom.load_3dra_series(tmp_path, None if automatic else "1.2.3")


def test_malformed_unrelated_series_does_not_block_a_valid_selection(tmp_path, monkeypatch):
    folder(tmp_path, monkeypatch, 0, same_series=False)
    assert dicom.load_3dra_series(tmp_path, "1.2.3").shape == (1, 2, 2)


def test_non_image_records_do_not_count_as_malformed_slices(tmp_path, monkeypatch):
    folder(tmp_path, monkeypatch, 0, non_image=True)
    assert dicom.load_3dra_series(tmp_path, "1.2.3").shape == (1, 2, 2)
