import numpy as np
import pytest
from webplanner.ranking.image_score import SacImageScorer


@pytest.mark.parametrize("option", [
    {"epochs": 0}, {"epochs": 1.5}, {"epochs": True}, {"batch_size": 0},
    {"batch_size": 2.5}, {"width": -1}, {"seed": -1}, {"seed": .5},
    {"crop_shape": (16, 16)}, {"crop_shape": (16, 0, 16)},
    {"crop_shape": (16, 16.5, 16)}, {"crop_mm": 0}, {"crop_mm": np.nan},
    {"lr": 0}, {"lr": np.inf}, {"alpha": -1}, {"alpha": np.nan},
])
def test_invalid_configuration_is_not_silently_truncated_or_ignored(option):
    with pytest.raises(ValueError):
        SacImageScorer(backend="cnn", **option)


def test_logistic_penalty_requires_positive_alpha():
    with pytest.raises(ValueError, match="alpha"):
        SacImageScorer(target="oversized", alpha=0)


def test_ridge_zero_penalty_and_numpy_integer_options_remain_supported():
    scorer = SacImageScorer(alpha=0, epochs=np.int64(1), crop_shape=(16, 16, 16))
    assert scorer.alpha == 0 and scorer.epochs == 1
