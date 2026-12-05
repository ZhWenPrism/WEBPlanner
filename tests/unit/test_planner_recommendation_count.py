
from types import SimpleNamespace

import numpy as np
import pytest

from webplanner.pipeline import WEBPlanner
from webplanner.ranking import ConditionalLogit, ReviewFlag
from webplanner.types import DeviceSize


@pytest.mark.parametrize("count", [0, -1, 1.5, True, np.bool_(True), "3"])
def test_planner_rejects_invalid_recommendation_budgets(count):
    with pytest.raises(ValueError, match="top_k"):
        WEBPlanner(ConditionalLogit(), ReviewFlag(tau=.5), top_k=count)


@pytest.mark.parametrize("count", [0, -1, 1.5, True, np.bool_(True)])
def test_rank_rejects_invalid_counts_before_prediction(monkeypatch, count):
    ranker = ConditionalLogit()
    monkeypatch.setattr(ranker, "predict_proba", lambda cs: np.array([.2, .8]))
    cs = SimpleNamespace(feasible=np.array([True, True]), sizes=[DeviceSize(4, 2), DeviceSize(5, 3)])
    with pytest.raises(ValueError, match="top_k"):
        ranker.rank(cs, count)


def test_numpy_integer_counts_keep_feasible_order_and_respect_available_sizes(monkeypatch):
    planner = WEBPlanner(ConditionalLogit(), ReviewFlag(tau=.5), top_k=np.int64(2))
    assert planner.top_k == 2 and type(planner.top_k) is int
    ranker = ConditionalLogit()
    monkeypatch.setattr(ranker, "predict_proba", lambda cs: np.array([.2, .8, 0.]))
    sizes = [DeviceSize(4, 2), DeviceSize(5, 3), DeviceSize(6, 3)]
    cs = SimpleNamespace(feasible=np.array([True, True, False]), sizes=sizes)
    assert [x[0] for x in ranker.rank(cs, np.int64(5))] == [sizes[1], sizes[0]]
