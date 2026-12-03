import pytest
from webplanner.config import load_config


@pytest.mark.parametrize("content", [
    "seed: 1\nseed: 2",
    "ranking: {top_k: 1, top_k: 3}",
    "ranking: &recursive {l2_grid: *recursive}",
])
def test_yaml_files_reject_duplicate_fields_and_recursive_aliases(tmp_path, content):
    source = tmp_path / "config.yaml"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate|recursive"):
        load_config(source)


@pytest.mark.parametrize("override", [
    "ranking={top_k: 1, top_k: 3}",
    "ranking.l2_grid=&recursive [*recursive]",
])
def test_overrides_use_the_same_yaml_integrity_rules(override):
    with pytest.raises(ValueError, match="duplicate|recursive"):
        load_config(overrides=[override])


def test_yaml_merges_shared_aliases_and_file_precedence_remain_supported(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 7", encoding="utf-8")
    source = tmp_path / "config.yaml"
    source.write_text("defaults: [base.yaml]\nseed: 9\n"
                      "ranking: {<<: {top_k: 2}, top_k: 4}\n"
                      "segmentation: {comparators: &names [unet3d]}\n"
                      "evaluation: {prespecified_subgroups: *names}", encoding="utf-8")
    cfg = load_config(source, ["seed=11"])
    assert cfg.seed == 11 and cfg.ranking.top_k == 4
    assert cfg.segmentation.comparators == cfg.evaluation.prespecified_subgroups == ["unet3d"]
