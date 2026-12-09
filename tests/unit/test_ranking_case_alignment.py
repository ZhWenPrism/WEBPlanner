from unittest.mock import Mock

import numpy as np
import pytest

from ranking_cases import make_cases
from webplanner.ranking import model_selection as module


def run(kind, sets, groups):
    if kind == "select":
        return module.select_l2(sets, None, groups, [.1], n_splits=2)
    if kind == "predict":
        return module.cross_val_predict(sets, None, groups, n_splits=2)
    if kind == "nested":
        return module.nested_cv(sets, None, groups, [.1], n_outer=2, n_inner=2)
    return module.leave_one_centre_out(
        sets, None, [s.centre for s in sets], groups, [.1], n_inner=2)


@pytest.mark.parametrize("kind", ["select", "predict", "nested", "loco"])
@pytest.mark.parametrize("failure", ["short", "long", "matrix", "missing", "nan"])
def test_invalid_patient_vector_never_reaches_model_fit(kind, failure, monkeypatch):
    sets = make_cases()
    groups = [s.patient_id for s in sets]
    if failure == "short":
        groups = groups[:-1]
    elif failure == "long":
        groups += ["extra"]
    elif failure == "matrix":
        groups = [[g] for g in groups]
    else:
        groups[0] = None if failure == "missing" else np.nan
    fit = Mock(side_effect=AssertionError("model fitting started"))
    monkeypatch.setattr(module.ConditionalLogit, "fit", fit)
    with pytest.raises(ValueError, match="groups"):
        run(kind, sets, groups)
    fit.assert_not_called()


@pytest.mark.parametrize("folds", [2., True])
def test_fold_counts_are_integer_settings(folds):
    with pytest.raises(ValueError, match="n_splits"):
        module.group_kfold(["a", "b", "c"], folds)


def test_repeated_patients_remain_together_and_each_row_is_tested_once():
    groups = ["a", "a", "b", "c", "c", "d"]
    splits = module.group_kfold(groups, np.int64(3), seed=4)
    seen = []
    for train, test in splits:
        assert set(np.array(groups)[train]).isdisjoint(np.array(groups)[test])
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(len(groups)))
