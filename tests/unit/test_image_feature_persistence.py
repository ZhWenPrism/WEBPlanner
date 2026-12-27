import pickle
import numpy as np
from webplanner.ranking.image_score import SacImageScorer, sac_descriptors, sac_crop, DESCRIPTOR_NAMES
from webplanner.types import Volume

def test_feature_values_and_fitted_scorer_survive_serialization(tmp_path):
    image=Volume(np.ones((6,6,6)),spacing=(1.,2.,3.))
    labels=np.zeros((6,6,6),dtype=np.uint8)
    labels[2:4,2:4,2:4]=1
    label_volume=Volume(labels,spacing=image.spacing)
    descriptor=sac_descriptors(image,label_volume)
    assert set(descriptor) == set(DESCRIPTOR_NAMES)
    assert descriptor["log_volume_mm3"] == float(np.log(48.))
    vector=np.array([descriptor[name] for name in DESCRIPTOR_NAMES])
    scorer=SacImageScorer().fit(np.stack([vector,vector+.1,vector+.2]),[0.,1.,2.])
    path=tmp_path/"scorer.pkl"
    path.write_bytes(pickle.dumps(scorer))
    restored=pickle.loads(path.read_bytes())
    np.testing.assert_array_equal(scorer.predict(vector[None]),restored.predict(vector[None]))
    crop=sac_crop(image,label_volume,shape=(3,4,5),extent_mm=4.)
    assert crop.shape == (2,3,4,5) and crop.dtype == np.float32
    assert np.isfinite(crop).all()
