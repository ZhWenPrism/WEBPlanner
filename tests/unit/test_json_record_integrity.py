import pytest

from webplanner.utils.io import read_json


@pytest.mark.parametrize("contents", [
    '{"value": NaN}', '{"value": Infinity}', '{"value": -Infinity}', '{"value": 1e999}',
    '{"case": 1, "case": 2}', '{"nested": {"value": 1, "value": 2}}',
])
def test_json_records_reject_ambiguous_keys_and_nonfinite_values(tmp_path, contents):
    path = tmp_path / "record.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        read_json(path)


def test_windows_bom_and_standard_json_values_are_preserved(tmp_path):
    path = tmp_path / "record.json"
    path.write_text('{"case": "合成样例", "value": 1.25, "available": false, "missing": null}', encoding="utf-8-sig")
    assert read_json(path) == {"case": "合成样例", "value": 1.25, "available": False, "missing": None}
