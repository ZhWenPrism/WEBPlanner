import pytest

pytest.importorskip("torch")

import torch
from torch import nn
from torch.utils.data import TensorDataset

from webplanner.segmentation import trainer


def dataset(n):
    return TensorDataset(torch.zeros(n, 1, 4, 4, 4),
                         torch.ones(n, 4, 4, 4, dtype=torch.long))


@pytest.mark.parametrize("train_n,val_n", [(0, None), (1, 0)])
def test_empty_dataset_does_not_create_output(tmp_path, monkeypatch, train_n, val_n):
    monkeypatch.setattr(trainer, "_environment", lambda: {})
    out = tmp_path / "run"
    cfg = trainer.TrainerConfig(epochs=1, iterations_per_epoch=1, val_iterations=1,
                                patch_size=(4, 4, 4), batch_size=1, augment=False,
                                amp=False, verbose=False, device="cpu", out_dir=str(out))
    model = trainer.SegmentationTrainer(cfg, nn.Conv3d(1, 5, 1))
    with pytest.raises(ValueError, match="datasets must not be empty"):
        model.fit(dataset(train_n), None if val_n is None else dataset(val_n))
    assert not out.exists()


def test_no_validation_dataset_remains_supported(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_environment", lambda: {})
    cfg = trainer.TrainerConfig(epochs=1, iterations_per_epoch=1, patch_size=(4, 4, 4),
                                batch_size=1, amp=False, verbose=False, device="cpu",
                                out_dir=str(tmp_path))
    result = trainer.SegmentationTrainer(cfg, nn.Conv3d(1, 5, 1)).fit(dataset(1))
    assert result["epochs_run"] == 1
    assert (tmp_path / "checkpoint_last.pt").is_file()
