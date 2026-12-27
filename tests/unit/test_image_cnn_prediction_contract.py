import numpy as np
import pytest
torch=pytest.importorskip("torch")
from torch import nn
from webplanner.ranking.image_score import SacImageScorer

class Scores(nn.Module):
    def __init__(self,dtype=torch.float32,failure=None):
        super().__init__()
        self.dtype,self.failure=dtype,failure
    def forward(self,x):
        shape=(len(x),1)
        if self.failure=="rows":
            shape=(len(x)+1,1)
        if self.failure=="columns":
            shape=(len(x),2)
        out=torch.full(shape,.5,dtype=self.dtype,device=x.device)
        if self.failure=="nan":
            out[0,0]=float("nan")
        if self.failure=="complex":
            out=out.to(torch.complex64)+1j
        return out

def scorer(net):
    result=SacImageScorer("cnn",batch_size=2,device="cpu")
    result.model_={"net":net,"mu":3.,"sd":2.}
    return result

@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_supported_dtypes_keep_one_denormalised_score_per_case(dtype):
    prediction=scorer(Scores(dtype)).predict(np.zeros((3,2,2,2,2)))
    np.testing.assert_array_equal(prediction,np.full(3,4.,dtype=float))
    assert prediction.dtype == np.dtype(float)

@pytest.mark.parametrize("failure",["rows","columns","nan","complex"])
def test_malformed_model_outputs_cannot_broadcast_or_reach_ranking_features(failure):
    with pytest.raises(ValueError,match="CNN image scores"):
        scorer(Scores(failure=failure)).predict(np.zeros((3,2,2,2,2)))
