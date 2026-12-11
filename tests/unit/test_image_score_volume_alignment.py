import numpy as np
import pytest
from webplanner.types import Volume
from webplanner.ranking.image_score import sac_crop, sac_descriptors


@pytest.mark.parametrize("extract", [sac_crop, sac_descriptors])
@pytest.mark.parametrize("field,value", [
    ("shape", (7, 8, 8)), ("spacing", (2., 1., 1.)),
    ("origin", (1., 0., 0.)), ("direction", (-1., 0., 0., 0., 1., 0., 0., 0., 1.)),
])
def test_misaligned_grids_are_rejected(extract, field, value):
    image = Volume(np.ones((8, 8, 8)), (1., 1., 1.))
    options = {} if field == "shape" else {field: value}
    shape = value if field == "shape" else image.shape
    spacing = options.pop("spacing", image.spacing)
    label = Volume(np.ones(shape, dtype=np.uint8), spacing, **options)
    with pytest.raises(ValueError, match=field):
        extract(image, label)


@pytest.mark.parametrize("extract", [sac_crop, sac_descriptors])
def test_nonfinite_images_cannot_produce_features(extract):
    image = np.ones((8, 8, 8))
    image.flat[0] = np.nan
    with pytest.raises(ValueError, match="image"):
        extract(image, np.ones_like(image))


def test_array_labels_inherit_the_supplied_image_grid():
    image = Volume(np.ones((8, 8, 8)), (2., 1., 1.), origin=(2., 3., 4.))
    labels = np.ones(image.shape, dtype=np.uint8)
    expected = sac_descriptors(image, Volume(labels, image.spacing, image.origin))
    assert sac_descriptors(image, labels) == expected
