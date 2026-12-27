import pickle
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from torch import nn
from webplanner.ranking import image_score

def test_seeded_cnn_fit_predictions_and_saved_state_keep_the_scorer_interface(monkeypatch,tmp_path):
    def network(in_ch,width):
        return nn.Sequential(nn.Conv3d(in_ch,1,1),nn.AdaptiveAvgPool3d(1),nn.Flatten(1))
    monkeypatch.setattr(image_score,"_build_cnn",network)
    features=np.random.default_rng(7).normal(size=(3,2,4,4,4))
    target=np.array([-1.,0.,1.])
    first=image_score.SacImageScorer("cnn",epochs=2,batch_size=2,device="cpu",seed=7).fit(features,target)
    second=image_score.SacImageScorer("cnn",epochs=2,batch_size=2,device="cpu",seed=7).fit(features,target)
    assert first.model_["history"] == second.model_["history"]
    for name,value in first.model_["net"].state_dict().items():
        torch.testing.assert_close(value,second.model_["net"].state_dict()[name],rtol=0,atol=0)
    prediction=first.predict(features)
    assert prediction.shape == (3,) and np.isfinite(prediction).all()
    path=tmp_path/"cnn-scorer.pkl"
    path.write_bytes(pickle.dumps(first))
    restored=pickle.loads(path.read_bytes())
    np.testing.assert_array_equal(prediction,restored.predict(features))
