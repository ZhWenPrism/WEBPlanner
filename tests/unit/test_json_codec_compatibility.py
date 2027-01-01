from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pytest
from webplanner.utils.io import read_json, write_json

@dataclass
class Record:
    label: str
    score: float

def test_json_codec_preserves_numpy_dataclasses_paths_and_utf8(tmp_path):
    path = write_json({"record": Record("合成样例", np.float32(.5)),
                       "values": np.array([1, 2]), "valid": np.bool_(True), "path": Path("relative")},
                      tmp_path / "nested" / "record.json")
    assert read_json(path) == {"record": {"label": "合成样例", "score": .5},
                               "values": [1, 2], "valid": True, "path": "relative"}
    assert "合成样例" in path.read_text(encoding="utf-8")
    assert len(list(path.parent.iterdir())) == 1

def test_json_encoder_failure_keeps_the_existing_record(tmp_path):
    path = write_json({"value": 1}, tmp_path / "record.json")
    before = path.read_bytes()
    with pytest.raises(TypeError):
        write_json({"value": object()}, path)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
