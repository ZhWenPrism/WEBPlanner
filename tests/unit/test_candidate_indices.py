import numpy as np
import pytest
from webplanner.ranking.features import CandidateSet
from webplanner.ranking.conditional_logit import ConditionalLogit, resolve_chosen
from webplanner.types import DeviceSize

def candidate(**indices):
    return CandidateSet("synthetic", [DeviceSize(4, 2), DeviceSize(5, 3)],
                        [[1.], [2.]], [True, False], ["width"], **indices)

@pytest.mark.parametrize("key", ["chosen_index", "chart_index"])
@pytest.mark.parametrize("index", [-1, 2, .5, True, np.bool_(False), "0"])
@pytest.mark.parametrize("encoded", [False, True])
def test_invalid_catalogue_indices_fail_at_construction(key, index, encoded):
    if encoded:
        saved = candidate().to_dict()
        saved[key] = index
        with pytest.raises(ValueError, match=key):
            CandidateSet.from_dict(saved)
    else:
        with pytest.raises(ValueError, match=key):
            candidate(**{key: index})

def test_infeasible_chosen_is_valid_and_training_policy_still_adds_it():
    case = candidate(chosen_index=np.int64(1), chart_index=np.int64(0))
    assert case.chosen == case.sizes[1]
    indices = resolve_chosen([case])
    mask, added = ConditionalLogit()._training_mask([case], case.feasible[None], indices, warn=False)
    assert added == 1 and mask.all() and not case.feasible[1]
    assert candidate().chosen is None
