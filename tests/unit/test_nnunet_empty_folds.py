import numpy as np
import pytest
from webplanner.data.nnunet_export import export_nnunet_dataset
from webplanner.types import Volume


@pytest.mark.parametrize("folds", [[], [{"train": [], "val": ["a"]}],
                                   [{"train": ["a"], "val": []}]])
def test_empty_folds_do_not_produce_an_untrainable_dataset(tmp_path, folds):
    volume = Volume(np.zeros((2, 2, 2), dtype=np.uint8), (1., 1., 1.))
    with pytest.raises(ValueError, match="fold|train and val"):
        export_nnunet_dataset([("a", volume, volume)], tmp_path, folds=folds, file_ending=".npz")
    assert not list(tmp_path.iterdir())


def test_unspecified_folds_remain_supported(tmp_path):
    volume = Volume(np.zeros((2, 2, 2), dtype=np.uint8), (1., 1., 1.))
    root = export_nnunet_dataset([("a", volume, volume)], tmp_path, file_ending=".npz")
    assert (root / "dataset.json").is_file()
    assert not (root / "splits_final.json").exists()
