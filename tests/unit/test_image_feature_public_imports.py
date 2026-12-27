from webplanner.ranking import image_features, image_score

def test_image_feature_imports_and_descriptor_order_remain_available():
    for name in ("sac_descriptors","sac_crop","sac_mask","width_step_target","DESCRIPTOR_NAMES"):
        assert getattr(image_score,name) is getattr(image_features,name)
