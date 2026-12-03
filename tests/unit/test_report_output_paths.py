import json
import pytest
from webplanner.pipeline.report import write_report
from webplanner.types import DeviceSize, PlanReport, Recommendation


def report(case_id):
    return PlanReport(case_id, [Recommendation(DeviceSize(4, 2), .8)], DeviceSize(4, 2), False, .2)


@pytest.mark.parametrize("case_id", ["", ".", "..", "../escape", "nested/id",
                                    "..\\escape", "bad\nname", "name:bad", 42])
def test_invalid_case_ids_cannot_select_another_output_path(tmp_path, case_id):
    with pytest.raises(ValueError, match="case_id"):
        write_report(report(case_id), tmp_path / "reports")


def test_absolute_case_id_cannot_override_the_report_directory(tmp_path):
    with pytest.raises(ValueError, match="case_id"):
        write_report(report(str(tmp_path / "escaped")), tmp_path / "reports")


def test_valid_unicode_case_ids_preserve_report_filenames_and_content(tmp_path):
    out = write_report(report("case 01_β"), tmp_path / "reports")
    data = json.loads((out / "case 01_β_plan.json").read_text(encoding="utf-8"))
    assert data["case_id"] == "case 01_β"
    assert (out / "case 01_β_plan.md").is_file()
