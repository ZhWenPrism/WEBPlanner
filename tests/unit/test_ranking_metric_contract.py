import numpy as np
import pytest
from webplanner.ranking import ranking_metrics
from webplanner.ranking.model_selection import CVResult

def test_ranking_metrics_keep_clipping_ties_and_case_averaging():
    probabilities=[np.array([.6,.4]),np.array([.5,.5])]
    chosen=np.array([1,1])
    result=ranking_metrics(probabilities,chosen)
    assert result["n"] == 2 and result["top1"] == .5 and result["top3"] == 1
    assert result["log_loss"] == pytest.approx(float(-np.log([.4,.5]).mean()))
    assert CVResult(probabilities,np.array([0,1])).metrics(chosen) == result

def test_invalid_probability_mass_is_rejected_before_aggregation():
    with pytest.raises(ValueError,match="sum to one"):
        ranking_metrics([np.array([.7,.7])],np.array([0]))
