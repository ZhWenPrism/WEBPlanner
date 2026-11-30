import json
from pathlib import Path
from unittest.mock import patch
import pytest
from webplanner.utils.repro import write_environment


def test_failed_environment_write_preserves_the_previous_record(tmp_path, monkeypatch):
    with patch("webplanner.utils.repro.environment", return_value={"python": "previous"}):
        path = write_environment(tmp_path)
    original = path.read_bytes()
    write_text = Path.write_text
    def fail(target, text, *args, **kwargs):
        write_text(target, text[:5], *args, **kwargs)
        raise OSError("simulated environment write failure")
    monkeypatch.setattr(Path, "write_text", fail)
    with patch("webplanner.utils.repro.environment", return_value={"python": "updated"}):
        with pytest.raises(OSError, match="simulated"):
            write_environment(tmp_path)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_environment_output_path_and_json_values_remain_unchanged(tmp_path):
    with patch("webplanner.utils.repro.environment", return_value={"packages": {"numpy": "test"}, "gpus": []}):
        path = write_environment(tmp_path / "nested")
    assert path == tmp_path / "nested/environment.json"
    assert json.loads(path.read_text()) == {"packages": {"numpy": "test"}, "gpus": []}
