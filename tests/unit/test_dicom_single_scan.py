from collections import Counter
from types import SimpleNamespace as NS
import numpy as np

from dicom_fixtures import stack_slice
from webplanner.data import dicom


def test_automatic_selection_scans_metadata_once_and_decodes_only_the_selected_series(tmp_path, monkeypatch):
    datasets = {}
    for index in range(64):
        path = tmp_path / f"volume-{index:03d}.dcm"
        path.touch()
        ds = stack_slice(index, value=index)
        ds.SeriesInstanceUID, ds.SeriesDescription = "1.2.3", "3DRA"
        datasets[path.name] = ds
    (tmp_path / "localizer.dcm").touch()
    datasets["localizer.dcm"] = NS(SeriesInstanceUID="1.2.4", Rows=2, Columns=2)
    (tmp_path / "notes.txt").touch()
    datasets["notes.txt"] = NS()
    calls = Counter()

    def read(path, stop_before_pixels=True):
        calls[(path.name, stop_before_pixels)] += 1
        if not stop_before_pixels:
            assert path.name.startswith("volume-")
        return datasets[path.name]

    monkeypatch.setattr(dicom, "_read", read)
    volume = dicom.load_3dra_series(tmp_path)
    assert volume.shape == (64, 2, 2)
    np.testing.assert_array_equal(volume.array[:, 0, 0], np.arange(64))
    assert sum(count for (_, metadata), count in calls.items() if metadata) == len(datasets)
    assert sum(count for (_, metadata), count in calls.items() if not metadata) == 64
    assert max(calls.values()) == 1
