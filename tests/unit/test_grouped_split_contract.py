import numpy as np
import pytest
from webplanner.ranking import group_kfold, check_no_overlap

def test_grouped_folds_cover_every_case_once_and_keep_patients_together():
    patients=np.array(["a","b","a","c","d","d","e"])
    folds=group_kfold(patients,3,seed=8)
    repeated=group_kfold(patients,3,seed=8)
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _,te in folds])),np.arange(len(patients)))
    for (train,test),(again_train,again_test) in zip(folds,repeated):
        np.testing.assert_array_equal(train,again_train)
        np.testing.assert_array_equal(test,again_test)
        assert not set(patients[train]) & set(patients[test])
        check_no_overlap(patients,train,test)
    with pytest.raises(AssertionError):
        check_no_overlap(patients,np.array([0]),np.array([2]))
