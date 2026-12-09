import numpy as np
import pytest

from webplanner.segmentation.trainer import TrainerConfig


@pytest.mark.parametrize("field,value", [
    ("patch_size", (4.5, 4, 4)), ("patch_size", (4, 0, 4)), ("patch_size", (4, 4)),
    ("in_ch", 0), ("n_classes", 1), ("num_workers", -1), ("seed", -1),
    ("lr", float("nan")), ("lr", 0), ("weight_decay", -1), ("grad_clip", float("inf")),
    ("grad_clip", 0), ("poly_exponent", -1), ("ema_alpha", 1.1), ("ema_alpha", -1),
    ("foreground_oversample", float("nan")), ("weight_dice", -1), ("weight_ce", -1),
])
def test_invalid_config_fails_before_model_or_output_creation(field, value):
    with pytest.raises(ValueError, match=field):
        TrainerConfig.from_dict({field: value})


def test_valid_nondefault_settings_keep_values_and_round_trip():
    config = TrainerConfig.from_dict({
        "patch_size": [np.int64(4), 6, 8], "batch_size": np.int64(1),
        "momentum": 0., "nesterov": False, "ema_alpha": 0., "foreground_oversample": 1.,
        "num_workers": 0, "seed": np.int64(9),
    })
    assert config.patch_size == (4, 6, 8)
    assert type(config.batch_size) is int
    assert type(config.seed) is int
    assert TrainerConfig.from_dict(config.to_dict()) == config


def test_nesterov_requires_a_momentum_term():
    with pytest.raises(ValueError, match="nesterov"):
        TrainerConfig(momentum=0., nesterov=True)
