import numpy as np
import pytest
from webplanner.ranking.image_score import sac_crop, sac_descriptors

@pytest.mark.parametrize("extract",[sac_crop,sac_descriptors])
@pytest.mark.parametrize("invalid",[-1,0.5,5,256])
def test_unknown_or_fractional_labels_cannot_be_silently_treated_as_background(extract,invalid):
    labels=np.ones((4,4,4),dtype=float)
    labels[0,0,0]=invalid
    with pytest.raises(ValueError,match="class IDs"):
        extract(np.ones((4,4,4)),labels)

def test_integer_valued_float_labels_keep_descriptor_values():
    image=np.arange(64,dtype=float).reshape(4,4,4)+1
    labels=np.ones((4,4,4),dtype=np.uint8)
    labels[0,0,0]=4
    assert sac_descriptors(image,labels) == sac_descriptors(image,labels.astype(float))
