from unittest.mock import Mock

import numpy as np
import pytest

from ranking_cases import make_cases
from webplanner.ranking import model_selection as module


def search(kind, sets, grid, metric="log_loss"):
    groups = [s.patient_id for s in sets]
    if kind == "select":
        return module.select_l2(sets, None, groups, grid, n_splits=2, metric=metric)
    if kind == "nested":
        return module.nested_cv(sets, None, groups, grid, n_outer=2, n_inner=2, metric=metric)
    return module.leave_one_centre_out(
        sets, None, [s.centre for s in sets], groups, grid, n_inner=2, metric=metric)


@pytest.mark.parametrize("kind", ["select", "nested", "loco"])
@pytest.mark.parametrize("grid", [[], [-.1], [float("nan")], [float("inf")], [[.1]], "1"])
def test_invalid_search_does_not_fit(kind, grid, monkeypatch):
    fit = Mock(side_effect=AssertionError("model fitting started"))
    monkeypatch.setattr(module.ConditionalLogit, "fit", fit)
    with pytest.raises(ValueError, match="l2 grid"):
        search(kind, make_cases(), grid)
    fit.assert_not_called()


@pytest.mark.parametrize("kind", ["select", "nested", "loco"])
def test_invalid_selection_metric_does_not_fit(kind, monkeypatch):
    fit = Mock(side_effect=AssertionError("model fitting started"))
    monkeypatch.setattr(module.ConditionalLogit, "fit", fit)
    with pytest.raises(ValueError, match="metric"):
        search(kind, make_cases(), [.1], metric="accuracy")
    fit.assert_not_called()


def test_valid_penalty_order_and_pooled_probabilities_are_preserved():
    sets = make_cases()
    values = [np.float32(.1), 1.]
    best, table = search("select", sets, values)
    assert [row["l2"] for row in table] == list(map(float, values))
    assert best in list(map(float, values))
    assert all(np.isfinite(row["log_loss"]) for row in table)


def test_nested_search_materialises_a_generator_for_every_outer_fold():
    result = search("nested", make_cases(), (value for value in [.1, 1.]))
    assert len(result.proba) == 12
    assert all(np.isfinite(values).all() and np.isclose(values.sum(), 1.)
               for values in result.proba)
