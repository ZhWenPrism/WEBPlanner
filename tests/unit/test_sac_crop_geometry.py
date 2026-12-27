import numpy as np
import pytest
from webplanner.ranking.image_score import sac_crop

@pytest.mark.parametrize("shape",[(0,3,3),(-1,3,3),(2.5,3,3),(3,3),(True,3,3)])
def test_invalid_crop_grids_are_rejected(shape):
    with pytest.raises(ValueError,match="shape"):
        sac_crop(np.ones((4,4,4)),np.ones((4,4,4)),shape=shape)

@pytest.mark.parametrize("extent",[0,-2,np.nan,np.inf])
def test_invalid_physical_extent_cannot_flip_or_collapse_a_crop(extent):
    with pytest.raises(ValueError,match="extent"):
        sac_crop(np.ones((4,4,4)),np.ones((4,4,4)),extent_mm=extent)

def test_valid_anisotropic_crop_keeps_two_channels():
    result=sac_crop(np.ones((4,4,4)),np.ones((4,4,4)),shape=(2,3,4),extent_mm=2)
    assert result.shape == (2,2,3,4)
    assert result.dtype == np.float32 and np.isfinite(result).all()
