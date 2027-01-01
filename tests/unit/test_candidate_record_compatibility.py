import pickle
import numpy as np
from webplanner.ranking import CandidateSet
from webplanner.ranking.features import CandidateSet as FeatureCandidateSet
from webplanner.types import DeviceSize

def test_candidate_records_preserve_legacy_import_pickle_and_column_selection():
    case = CandidateSet("synthetic", [DeviceSize(4, 2), DeviceSize(5, 3)],
                        [[1., 2.], [3., 4.]], [True, False], ["width", "shape"],
                        chosen_index=1, chart_index=0, patient_id="synthetic-patient",
                        centre="synthetic-centre", fallback=True, info={"width": 4.})
    assert FeatureCandidateSet is CandidateSet
    payload = pickle.dumps(case, protocol=0).replace(
        b"webplanner.ranking.candidates", b"webplanner.ranking.features")
    restored = pickle.loads(payload)
    assert restored.to_dict() == case.to_dict()
    selected = restored.select(["shape", "width"])
    np.testing.assert_array_equal(selected.X, [[2., 1.], [4., 3.]])
    assert selected.chosen == case.chosen and selected.chart_index == case.chart_index
    selected.X[0, 0] = 999
    selected.info["width"] = 999
    assert case.X[0, 1] == 2. and restored.info["width"] == 4.
