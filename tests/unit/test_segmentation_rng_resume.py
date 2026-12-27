import pytest

pytest.importorskip("torch")

import random

import numpy as np
import torch
from torch import nn

from webplanner.data.dataset import PatchDataset
from webplanner.segmentation import trainer


def model(tmp_path, monkeypatch, resume=False):
    monkeypatch.setattr(trainer, "_environment", lambda: {"fixture": True})
    torch.manual_seed(90)
    network = nn.Sequential(nn.Conv3d(1, 2, 1), nn.Dropout(.3))
    config = trainer.TrainerConfig(
        epochs=2, iterations_per_epoch=2, batch_size=1, patch_size=(4, 4, 4),
        n_classes=2, deep_supervision=False, augment=False, amp=False,
        device="cpu", seed=11, verbose=False, out_dir=str(tmp_path), resume=resume)
    return trainer.SegmentationTrainer(config, network)


def samples():
    image = np.arange(64, dtype=np.float32).reshape(4, 4, 4) / 64
    label = (image > .5).astype(np.int64)
    return PatchDataset([(image, label), (image[::-1].copy(), label[::-1].copy())],
                        patch_size=(4, 4, 4), seed=7)


def draw():
    return random.random(), np.random.random(4), torch.rand(4)


def same(left, right):
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    torch.testing.assert_close(left[2], right[2], rtol=0, atol=0)


def test_checkpoint_restores_python_numpy_and_torch_streams(tmp_path, monkeypatch):
    original = model(tmp_path, monkeypatch)
    draw()
    original.save_checkpoint(tmp_path / "state.pt")
    expected = draw()
    restored = model(tmp_path / "other", monkeypatch)
    restored.load_checkpoint(tmp_path / "state.pt")
    same(draw(), expected)


def test_weights_only_loading_keeps_the_callers_random_streams(tmp_path, monkeypatch):
    original = model(tmp_path, monkeypatch)
    original.save_checkpoint(tmp_path / "state.pt")
    random.seed(999); np.random.seed(999); torch.manual_seed(999)
    expected = draw()
    random.seed(999); np.random.seed(999); torch.manual_seed(999)
    original.load_checkpoint(tmp_path / "state.pt", weights_only=True)
    same(draw(), expected)


def test_checkpoints_without_rng_state_remain_loadable(tmp_path, monkeypatch):
    original = model(tmp_path, monkeypatch)
    path = original.save_checkpoint(tmp_path / "state.pt")
    saved = torch.load(path, weights_only=False)
    saved.pop("rng_state", None)
    torch.save(saved, path)
    original.load_checkpoint(path)
    assert original.epoch == 0


def test_interrupted_cpu_training_matches_uninterrupted_updates(tmp_path, monkeypatch):
    complete = model(tmp_path / "complete", monkeypatch)
    complete.fit(samples())
    interrupted = model(tmp_path / "resumed", monkeypatch)
    log_row = interrupted._log_row

    def stop_after_first_epoch(row):
        log_row(row)
        raise InterruptedError("synthetic interruption after completed checkpoint")

    interrupted._log_row = stop_after_first_epoch
    with pytest.raises(InterruptedError):
        interrupted.fit(samples())
    resumed = model(tmp_path / "resumed", monkeypatch, resume=True)
    resumed.fit(samples())
    for name, value in complete.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value, rtol=0, atol=0)
    assert [row["train_loss"] for row in complete.history] == [
        row["train_loss"] for row in resumed.history]
