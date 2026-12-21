import copy

import numpy as np
import pytest

from webplanner.ranking.conditional_logit import ConditionalLogit
from webplanner.ranking.features import CandidateSet
from webplanner.types import DeviceSize


def state():
    return dict(l2=1., standardize=True, max_iter=20, tol=1e-8,
                names=["width", "height"], beta=[.4, -.2], mean=[0., 1.], scale=[2., 3.])


@pytest.mark.parametrize("key,value", [
    ("beta", [1]), ("beta", [[1, 2]]), ("beta", [np.nan, 1]),
    ("mean", [0, np.inf]), ("scale", [0, 1]), ("scale", [-1, 1]),
    ("scale", [1]), ("names", ["a", "a"]), ("names", ["a", ""]),
    ("names", []), ("beta", np.array([1 + 1j, 2])),
])
def test_malformed_ranker_vectors_fail_during_load(key, value):
    saved = state()
    saved[key] = value
    with pytest.raises(ValueError, match="ranker"):
        ConditionalLogit.from_dict(saved)


def test_loaded_coefficients_own_their_input_and_roundtrip_probabilities():
    saved = state()
    for key in ("beta", "mean", "scale"):
        saved[key] = np.asarray(saved[key])
    expected = copy.deepcopy(saved)
    model = ConditionalLogit.from_dict(saved)
    for key in ("beta", "mean", "scale"):
        saved[key][:] = 99
        np.testing.assert_array_equal(getattr(model, key + "_"), expected[key])
    case = CandidateSet("synthetic", [DeviceSize(4, 2), DeviceSize(5, 3)],
                        np.array([[1., 2.], [2., 4.]]), np.ones(2, bool), ["width", "height"])
    restored = ConditionalLogit.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.predict_proba(case), model.predict_proba(case), rtol=0, atol=0)
