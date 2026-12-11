import numpy as np
import pytest
from webplanner.data.nnunet_export import export_nnunet_dataset
from webplanner.types import Volume


@pytest.mark.parametrize("fault", [np.nan, np.inf, -np.inf, 1e40, 1+2j])
def test_invalid_later_image_leaves_output_untouched(tmp_path, fault):
    valid = Volume(np.zeros((2, 2, 2), dtype=np.uint8), (1., 1., 1.))
    values = np.ones((2, 2, 2), dtype=complex if isinstance(fault, complex) else float)
    values.flat[0] = fault
    invalid = Volume(values, valid.spacing)
    with pytest.raises(ValueError, match="image"):
        export_nnunet_dataset([("good", valid, valid), ("bad", invalid, valid)],
                              tmp_path, file_ending=".npz")
    assert not list(tmp_path.iterdir())


def test_empty_image_is_rejected_before_export(tmp_path):
    volume = Volume(np.empty((0, 2, 2)), (1., 1., 1.))
    with pytest.raises(ValueError, match="image"):
        export_nnunet_dataset([("empty", volume, volume)], tmp_path, file_ending=".npz")
    assert not list(tmp_path.iterdir())
