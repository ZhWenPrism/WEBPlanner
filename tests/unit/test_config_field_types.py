import pytest
from webplanner.config import load_config


@pytest.mark.parametrize("override", [
    'segmentation.mirror_tta="false"', "seed=true", "data.n_folds=2.5",
    'data.spacing_mm="0.3"', "data.spacing_mm=.nan", "output_dir=42",
    "segmentation.ensemble_folds=[0, 1.5]", "segmentation.comparators=unet3d",
    "ranking.l2_grid=[0.1, .inf]", "evaluation.prespecified_subgroups=[1]",
])
def test_type_mismatches_fail_before_they_change_pipeline_behaviour(override):
    with pytest.raises(ValueError, match="configuration"):
        load_config(overrides=[override])


def test_valid_yaml_scalars_lists_and_saved_configuration_round_trip(tmp_path):
    cfg = load_config(overrides=["segmentation.mirror_tta=false", "data.crop_mm=40",
                                 "segmentation.ensemble_folds=[0, 2]",
                                 "ranking.l2_grid=[1, 0.1]", "output_dir=output"])
    assert cfg.segmentation.mirror_tta is False
    assert cfg.data.crop_mm == 40. and type(cfg.data.crop_mm) is float
    assert cfg.ranking.l2_grid == [1., .1]
    assert load_config(cfg.save(tmp_path / "config.yaml")) == cfg
