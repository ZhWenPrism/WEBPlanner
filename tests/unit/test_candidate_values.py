import numpy as np
import pytest
from webplanner.ranking.features import CandidateSet
from webplanner.types import DeviceSize

def candidate(**updates):
    values = dict(case_id="synthetic", sizes=[DeviceSize(4, 2), DeviceSize(5, 3)],
                  X=[[1., 2.], [3., 4.]], feasible=[True, False], names=["width", "height"])
    values.update(updates)
    return CandidateSet(**values)

@pytest.mark.parametrize("updates", [
    {"X": [[np.nan, 2], [3, 4]]}, {"X": [[1, np.inf], [3, 4]]},
    {"X": np.array([[1+2j, 2], [3, 4]])}, {"X": [["1", "2"], ["3", "4"]]},
    {"feasible": [True, np.nan]}, {"feasible": [1, 2]},
    {"feasible": ["True", "False"]}, {"feasible": np.array([1+1j, 0])},
    {"names": ["width", "width"]}, {"names": ["width", " "]},
])
@pytest.mark.parametrize("encoded", [False, True])
def test_invalid_candidate_values_are_not_coerced(updates, encoded):
    if encoded:
        saved = candidate().to_dict()
        saved.update(updates)
        with pytest.raises(ValueError):
            CandidateSet.from_dict(saved)
    else:
        with pytest.raises(ValueError):
            candidate(**updates)

def test_binary_masks_and_finite_numpy_features_roundtrip():
    case = candidate(X=np.array([[1, 2], [3, 4]], np.float32), feasible=[1, 0])
    restored = CandidateSet.from_dict(case.to_dict())
    np.testing.assert_array_equal(restored.X, case.X)
    np.testing.assert_array_equal(restored.feasible, [True, False])
