
import json

import pytest

from webplanner.device.catalogue import Catalogue
from webplanner.pipeline import WEBPlanner
from webplanner.ranking import ConditionalLogit, FeatureBuilder, ReviewFlag

def make_planner():
    catalogue = Catalogue.default()
    builder = FeatureBuilder(catalogue, image_score=False)
    names = list(builder.names)
    ranker = ConditionalLogit.from_dict({
        "l2": 1., "standardize": True, "max_iter": 5, "tol": 1e-8, "names": names,
        "beta": [0.]*len(names), "mean": [0.]*len(names), "scale": [1.]*len(names),
    })
    return WEBPlanner(ranker, ReviewFlag(tau=.5), catalogue=catalogue, builder=builder)


@pytest.mark.parametrize("key,value", [("files", {}), ("name", "other model"), ("version", "other version")])
def test_extra_metadata_cannot_override_manifest_integrity_fields(tmp_path, key, value):
    planner = make_planner()
    target = planner.lock(tmp_path / "locked")
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    with pytest.raises(ValueError, match="reserved"):
        planner.lock(target, extra={key: value})
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


def test_additional_metadata_preserves_the_standard_manifest_and_round_trip(tmp_path):
    planner = make_planner()
    target = planner.lock(tmp_path / "locked", extra={"development_centres": ["synthetic"]})
    card = json.loads((target / "model_card.json").read_text(encoding="utf-8"))
    assert card["development_centres"] == ["synthetic"]
    assert card["name"] == "WEBPlanner" and "ranker.json" in card["files"]
    loaded = WEBPlanner.from_directory(target)
    assert loaded.ranker.names_ == planner.ranker.names_


def test_invalid_metadata_types_fail_before_creating_an_output_directory(tmp_path):
    with pytest.raises(ValueError, match="metadata"):
        make_planner().lock(tmp_path / "locked", extra=["metadata"])
    assert not (tmp_path / "locked").exists()
