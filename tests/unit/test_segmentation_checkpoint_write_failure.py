import pytest

pytest.importorskip("torch")

from pathlib import Path
import torch
from torch import nn

from webplanner.segmentation import trainer


def network(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_environment", lambda: {})
    cfg = trainer.TrainerConfig(epochs=1, iterations_per_epoch=1, val_iterations=1,
                                patch_size=(4, 4, 4), amp=False, verbose=False,
                                device="cpu", out_dir=str(tmp_path))
    return trainer.SegmentationTrainer(cfg, nn.Conv3d(1, 5, 1))


def test_failed_checkpoint_write_preserves_existing_files_and_cleans_its_own_temp(tmp_path, monkeypatch):
    model = network(tmp_path, monkeypatch)
    target = tmp_path / "checkpoint.pt"
    target.write_bytes(b"previous checkpoint")
    other = tmp_path / "checkpoint.pt.tmp"
    other.write_bytes(b"other writer")

    def fail(state, destination):
        Path(destination).write_bytes(b"partial checkpoint")
        raise OSError("checkpoint serialization failed")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="checkpoint serialization failed"):
        model.save_checkpoint(target)
    assert target.read_bytes() == b"previous checkpoint"
    assert other.read_bytes() == b"other writer"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.pt", "checkpoint.pt.tmp"]


def test_successive_checkpoints_use_distinct_temporary_files_and_round_trip(tmp_path, monkeypatch):
    model = network(tmp_path, monkeypatch)
    target = tmp_path / "checkpoint.pt"
    saved, save = [], torch.save

    def record(state, destination):
        saved.append(str(destination))
        return save(state, destination)

    monkeypatch.setattr(torch, "save", record)
    for epoch in (1, 2):
        model.epoch = epoch
        model.save_checkpoint(target)
    assert len(set(saved)) == 2
    result = torch.load(target, map_location="cpu", weights_only=False)
    assert result["epoch"] == 2
    for name, value in model.model.state_dict().items():
        torch.testing.assert_close(result["model"][name], value, rtol=0, atol=0)
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pt"]
