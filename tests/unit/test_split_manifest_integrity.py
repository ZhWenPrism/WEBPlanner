import json
import pytest
from webplanner.data.splits import SplitManifest


def payload():
    return {"development": ["a", "b"], "external": ["e"], "external_centre": "outside",
            "folds": [{"name": "fold_0", "train": ["a"], "val": ["b"]},
                      {"name": "fold_1", "train": ["b"], "val": ["a"]}], "seed": 7}


@pytest.mark.parametrize("fault", ["overlap", "duplicate", "empty_id", "external_in_fold",
                                   "within_fold_overlap", "missing_case", "repeated_validation",
                                   "duplicate_name", "empty_train"])
def test_invalid_saved_partitions_are_rejected(tmp_path, fault):
    data = payload()
    if fault == "overlap": data["external"] = ["a"]
    if fault == "duplicate": data["development"] = ["a", "a", "b"]
    if fault == "empty_id": data["development"][0] = ""
    if fault == "external_in_fold": data["folds"][0]["train"].append("e")
    if fault == "within_fold_overlap": data["folds"][0]["train"].append("b")
    if fault == "missing_case": data["development"].append("c")
    if fault == "repeated_validation":
        data["folds"][1].update(train=["a"], val=["b"])
    if fault == "duplicate_name": data["folds"][1]["name"] = "fold_0"
    if fault == "empty_train": data["folds"][0]["train"] = []
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        SplitManifest.from_json(path)


@pytest.mark.parametrize("text", [
    '{"development":["a"],"development":["b"],"external":[],"external_centre":null}',
    '{"development":[],"external":[],"external_centre":null,"seed":NaN}',
])
def test_ambiguous_json_cannot_replace_split_membership(tmp_path, text):
    path = tmp_path / "splits.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        SplitManifest.from_json(path)


def test_mutated_manifest_is_checked_before_replacing_a_file(tmp_path):
    path = tmp_path / "splits.json"
    path.write_bytes(b"previous")
    data = payload()
    data["folds"] = []
    manifest = SplitManifest(**data)
    manifest.external.append("a")
    with pytest.raises(ValueError):
        manifest.to_json(path)
    assert path.read_bytes() == b"previous"


def test_valid_manifest_with_bom_retains_order(tmp_path):
    data = payload()
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(data), encoding="utf-8-sig")
    loaded = SplitManifest.from_json(path)
    assert loaded.folds[0].train == ["a"] and loaded.folds[0].val == ["b"]
