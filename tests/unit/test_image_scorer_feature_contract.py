import numpy as np
import pytest
from webplanner.ranking.image_score import SacImageScorer


@pytest.mark.parametrize("fault", ["nan", "infinite", "float32_overflow", "rank", "empty_channel"])
def test_cnn_features_fail_before_model_construction(monkeypatch, fault):
    scorer = SacImageScorer(backend="cnn", epochs=1)
    features = np.zeros((2, 2, 16, 16, 16))
    if fault == "rank":
        features = features[:, 0]
    elif fault == "empty_channel":
        features = features[:, :0]
    else:
        features.flat[0] = {"nan": np.nan, "infinite": np.inf, "float32_overflow": 1e40}[fault]
    calls = []
    monkeypatch.setattr(scorer, "_fit_cnn", lambda *args: calls.append(True))
    with pytest.raises(ValueError, match="features"):
        scorer.fit(features, [0., 1.])
    assert not calls


def test_invalid_prediction_features_do_not_enter_the_network(monkeypatch):
    scorer = SacImageScorer(backend="cnn")
    scorer.model_ = {}
    calls = []
    monkeypatch.setattr(scorer, "_predict_cnn", lambda *args: calls.append(True))
    with pytest.raises(ValueError, match="features"):
        scorer.predict(np.full((1, 2, 16, 16, 16), np.nan))
    assert not calls
