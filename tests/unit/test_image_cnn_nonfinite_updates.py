import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from webplanner.ranking import image_score


class Tiny(torch.nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(1.))
        if fault == "gradient":
            self.value.register_hook(lambda grad: grad * float("inf"))
        self.fault = fault

    def forward(self, x):
        return self.value.expand(len(x), 1) * (float("nan") if self.fault == "loss" else 1.)


@pytest.mark.parametrize("fault", ["loss", "gradient"])
def test_invalid_updates_leave_the_existing_scorer_usable(monkeypatch, fault):
    network = Tiny(fault)
    monkeypatch.setattr(image_score, "_build_cnn", lambda *args: network)
    scorer = image_score.SacImageScorer(backend="cnn", epochs=1, device="cpu")
    previous = {"previous": True}
    scorer.model_ = previous
    with pytest.raises(ValueError, match="finite"):
        scorer.fit(np.zeros((2, 2, 16, 16, 16)), [0., 1.])
    assert scorer.model_ is previous
    assert network.value.item() == 1.
