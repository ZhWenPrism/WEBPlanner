import numpy as np
import pytest
from webplanner.ranking.conditional_logit import ConditionalLogit
from webplanner.ranking.features import CandidateSet
from webplanner.types import DeviceSize

def model(beta=2., mean=0., scale=1.):
    return ConditionalLogit.from_dict(dict(l2=1., standardize=True, max_iter=20, tol=1e-8,
        names=["width"], beta=[beta], mean=[mean], scale=[scale]))

def candidate(values, mask=(True, True)):
    return CandidateSet("synthetic", [DeviceSize(4, 2), DeviceSize(5, 3)],
                        np.asarray(values)[:, None], mask, ["width"])

@pytest.mark.parametrize("method", ["utility", "predict_proba", "rank"])
@pytest.mark.parametrize("ranker,values", [
    (model(), [1e308, 0.]), (model(mean=-1e308), [1e308, 0.]),
    (model(scale=1e-308), [1e308, 0.]),
])
def test_nonfinite_feasible_utility_cannot_produce_a_ranking(method, ranker, values):
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="utilities"):
        getattr(ranker, method)(candidate(values))

def test_extreme_infeasible_rows_do_not_participate_in_prediction():
    case = candidate([1., 1e308], (True, False))
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(model().predict_proba(case), [1., 0.])
        np.testing.assert_array_equal(model().utility(case), [2., -np.inf])

def test_finite_utilities_retain_stable_softmax():
    case = candidate([1., 2.])
    expected = np.exp([2., 4.] - np.array(4.))
    expected /= expected.sum()
    np.testing.assert_array_equal(model().predict_proba(case), expected)
