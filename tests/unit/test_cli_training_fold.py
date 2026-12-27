import pytest

pytest.importorskip("torch")

import argparse
import inspect
from types import SimpleNamespace
from unittest.mock import Mock
from webplanner.cli.main import cmd_train_seg

@pytest.mark.parametrize("fold", [-1, 2])
def test_invalid_fold_cannot_select_a_different_training_partition(fold, monkeypatch):
    owner = inspect.getmodule(cmd_train_seg)
    config = SimpleNamespace(segmentation=SimpleNamespace(backend="native"))
    monkeypatch.setattr(owner, "_cfg", lambda a: config)
    monkeypatch.setattr(owner, "_records", lambda cfg: [])
    manifest = SimpleNamespace(folds=[SimpleNamespace(name="fold0"), SimpleNamespace(name="fold1")])
    monkeypatch.setattr(owner, "_manifest", lambda cfg,recs: manifest)
    output = Mock(side_effect=AssertionError("training output must not be created"))
    monkeypatch.setattr(owner, "_outdir", output)
    with pytest.raises(ValueError, match="fold"):
        cmd_train_seg(argparse.Namespace(fold=fold))
    output.assert_not_called()
