
import hashlib
import json

import pytest

from webplanner.device.catalogue import Catalogue
from webplanner.pipeline import WEBPlanner
from webplanner.pipeline.planner import LOCK_FILES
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


def edit_card(target, update):
    path = target / "model_card.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    update(card)
    path.write_text(json.dumps(card), encoding="utf-8")


@pytest.mark.parametrize("file", LOCK_FILES)
def test_missing_required_checksum_cannot_disable_artifact_verification(tmp_path, file):
    target = make_planner().lock(tmp_path / "locked")
    edit_card(target, lambda card: card["files"].pop(file))
    with pytest.raises(ValueError, match="missing required"):
        WEBPlanner.from_directory(target)


@pytest.mark.parametrize("kind", ["parent", "absolute"])
def test_manifest_paths_cannot_read_checksums_outside_the_locked_directory(tmp_path, kind):
    target = make_planner().lock(tmp_path / "locked")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"synthetic outside artifact")
    key = "../outside.bin" if kind == "parent" else str(outside.resolve())
    digest = hashlib.sha256(outside.read_bytes()).hexdigest()
    edit_card(target, lambda card: card["files"].update({key: digest}))
    with pytest.raises(ValueError, match="inside"):
        WEBPlanner.from_directory(target)


def test_unlisted_stale_scorers_do_not_enter_a_newly_locked_model(tmp_path):
    target = make_planner().lock(tmp_path / "locked")
    (target / "image_scorer.pkl").write_bytes(b"unlisted stale scorer")
    loaded = WEBPlanner.from_directory(target)
    assert loaded.image_scorer is None
    assert (target / "image_scorer.pkl").read_bytes() == b"unlisted stale scorer"


def test_explicitly_disabled_verification_still_supports_existing_model_files(tmp_path):
    target = make_planner().lock(tmp_path / "locked")
    edit_card(target, lambda card: card.update(files={}))
    assert WEBPlanner.from_directory(target, verify=False).top_k == 3
