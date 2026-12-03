import json
from pathlib import Path
import pytest

from webplanner.pipeline.report import to_markdown, write_report
from test_report_output_paths import report


def test_partial_markdown_write_preserves_existing_report_and_cleans_tempfile(tmp_path, monkeypatch):
    target = tmp_path / "case_plan.md"
    target.write_text("previous report", encoding="utf-8")
    write = Path.write_text

    def fail(path, data, *args, **kwargs):
        if path.suffix == ".md":
            write(path, "partial report", encoding="utf-8")
            raise OSError("report write failed")
        return write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail)
    with pytest.raises(OSError, match="report write failed"):
        write_report(report("case"), tmp_path)
    assert target.read_text(encoding="utf-8") == "previous report"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case_plan.json", "case_plan.md"]


def test_formatting_failure_does_not_replace_the_existing_json_record(tmp_path):
    target = tmp_path / "case_plan.json"
    target.write_text("previous record", encoding="utf-8")
    value = report("case")
    value.top[0].probability = "0.8"
    with pytest.raises(ValueError):
        write_report(value, tmp_path)
    assert target.read_text(encoding="utf-8") == "previous record"


def test_report_fields_and_tables_remain_without_a_boilerplate_block(tmp_path):
    value = report("case")
    out = write_report(value, tmp_path)
    data = json.loads((out / "case_plan.json").read_text(encoding="utf-8"))
    text = to_markdown(value)
    assert "disclaimer" not in data and "> " not in text
    assert data["top"] == [{"size": "4x2", "probability": .8, "deployment": None}]
    assert text.startswith("# WEB planning report: case\n")
    assert "| 1 | 4x2 | 0.80 |" in text
