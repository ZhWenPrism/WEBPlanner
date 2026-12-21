import json
import pickle

import pytest

pytest.importorskip("torch")
from webplanner.segmentation.trainer import TrainerConfig


def test_native_configuration_keeps_its_public_serialization_contract():
    original = TrainerConfig(network="unet3d", network_kwargs={"features": [4, 8]},
                             patch_size=(16, 20, 24), epochs=7, seed=31)
    payload = json.loads(json.dumps(original.to_dict()))
    restored = TrainerConfig.from_dict(payload)
    assert restored.to_dict() == original.to_dict()
    assert pickle.loads(pickle.dumps(original)).to_dict() == original.to_dict()


def test_configuration_still_rejects_invalid_values_after_json_roundtrip():
    payload = TrainerConfig().to_dict()
    payload["iterations_per_epoch"] = 0
    with pytest.raises(ValueError, match="iterations_per_epoch"):
        TrainerConfig.from_dict(payload)


def test_configuration_can_be_loaded_without_importing_pytorch():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; from webplanner.segmentation import TrainerConfig; "
         "assert TrainerConfig().to_dict()['network'] == 'residual_unet'; "
         "assert 'torch' not in sys.modules"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_legacy_trainer_config_pickles_still_load():
    original_module = TrainerConfig.__module__
    try:
        TrainerConfig.__module__ = "webplanner.segmentation.trainer"
        payload = pickle.dumps(TrainerConfig(patch_size=(8, 8, 8)))
    finally:
        TrainerConfig.__module__ = original_module
    assert pickle.loads(payload).patch_size == (8, 8, 8)
