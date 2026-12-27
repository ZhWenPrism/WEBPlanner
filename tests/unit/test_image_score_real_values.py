import numpy as np
import pytest
from webplanner.ranking.image_score import SacImageScorer

@pytest.mark.parametrize("method", ["fit","oof"])
@pytest.mark.parametrize("field", ["features","target"])
def test_complex_values_cannot_be_silently_projected_onto_real_training_data(method,field):
    features=np.arange(12,dtype=float).reshape(4,3)
    target=np.array([0.,1.,2.,3.])
    if field=="features":
        features=features.astype(complex)+1j
    else:
        target=target.astype(complex)+1j
    scorer=SacImageScorer()
    with pytest.raises(ValueError,match="real"):
        if method=="fit":
            scorer.fit(features,target)
        else:
            scorer.fit_predict_oof(features,target,groups=["a","b","c","d"],n_splits=2)
    assert scorer.model_ is None

def test_real_descriptor_fit_and_oof_scores_remain_finite():
    features=np.arange(12,dtype=float).reshape(4,3)
    target=np.array([0.,1.,2.,3.])
    scorer=SacImageScorer().fit(features,target)
    assert np.isfinite(scorer.predict(features)).all()
    assert np.isfinite(scorer.fit_predict_oof(features,target,["a","b","c","d"],n_splits=2)).all()
