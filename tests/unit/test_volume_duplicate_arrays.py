from io import BytesIO
import warnings
import zipfile
import numpy as np
import pytest
from webplanner.utils.io import load_volume, save_volume
from webplanner.types import Volume

@pytest.mark.parametrize("key", ["array", "spacing", "origin", "direction"])
def test_duplicate_volume_members_are_rejected(tmp_path, key):
    path = tmp_path / "synthetic.npz"
    values = dict(array=np.ones((2, 3, 4)), spacing=np.ones(3), origin=np.zeros(3),
                  direction=np.eye(3).ravel())
    np.savez(path, **values)
    buffer = BytesIO()
    np.save(buffer, values[key], allow_pickle=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr(key + ".npy", buffer.getvalue())
    with pytest.raises(ValueError, match="repeat"):
        load_volume(path)

def test_unambiguous_volume_archives_keep_array_and_geometry(tmp_path):
    volume = Volume(np.arange(24).reshape(2, 3, 4), (.5, 1., 2.))
    loaded = load_volume(save_volume(volume, tmp_path / "valid.npz"))
    np.testing.assert_array_equal(loaded.array, volume.array)
    assert loaded.spacing == volume.spacing
    assert loaded.origin == volume.origin and loaded.direction == volume.direction
