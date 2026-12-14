from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pytest

from webplanner.utils.io import read_json, write_json


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"),
                                  np.float32(np.nan), np.array([1., np.inf])])
def test_nonfinite_output_does_not_replace_an_existing_record(tmp_path, value):
    path = tmp_path / "record.json"
    original = b'{"previous": true}'
    path.write_bytes(original)
    with pytest.raises(ValueError):
        write_json({"nested": {"measurement": value}}, path)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["record.json"]


def test_supported_metadata_types_keep_their_json_representation(tmp_path):
    @dataclass
    class Record:
        spacing: np.ndarray
        filename: Path
    value = Record(np.array([.5, 1., 2.], np.float32), Path("synthetic.npz"))
    path = write_json({"record": value, "enabled": np.bool_(True), "rows": np.int64(3)}, tmp_path / "record.json")
    assert read_json(path) == {"record": {"spacing": [.5, 1., 2.], "filename": "synthetic.npz"},
                               "enabled": True, "rows": 3}
