import numpy as np
import pytest
from webplanner.data.nnunet_export import export_nnunet_dataset
from webplanner.types import Volume


@pytest.mark.parametrize("identifiers", [("case", "CASE"), ("Patient_01", "patient_01")])
def test_case_insensitive_collisions_fail_before_writes(tmp_path, identifiers):
    volume = Volume(np.zeros((2, 2, 2), dtype=np.uint8), (1., 1., 1.))
    with pytest.raises(ValueError, match="case-insensitive"):
        export_nnunet_dataset([(name, volume, volume) for name in identifiers],
                              tmp_path, file_ending=".npz")
    assert not list(tmp_path.iterdir())


def test_distinct_identifiers_are_exported_without_case_changes(tmp_path):
    volume = Volume(np.zeros((2, 2, 2), dtype=np.uint8), (1., 1., 1.))
    root = export_nnunet_dataset([("Case_a", volume, volume), ("Case_b", volume, volume)],
                                  tmp_path, file_ending=".npz")
    assert sorted(p.name for p in (root / "labelsTr").iterdir()) == ["Case_a.npz", "Case_b.npz"]
