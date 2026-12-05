
import copy

import pytest
import yaml

from webplanner.device.catalogue import Catalogue, WEB17


@pytest.mark.parametrize("kind", ["root", "width"])
def test_duplicate_yaml_keys_cannot_silently_replace_catalogue_values(tmp_path, kind):
    payload = yaml.safe_dump(WEB17, sort_keys=False)
    if kind == "root":
        payload += "\nname: duplicate\n"
    else:
        payload = payload.replace("heights:\n", "heights:\n  4.0: [2.0]\n", 1)
    path = tmp_path / "catalogue.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        Catalogue.from_yaml(path)


def test_distinct_text_keys_cannot_collapse_to_the_same_numeric_width():
    data = copy.deepcopy(WEB17)
    data["heights"]["4.0"] = [99.]
    with pytest.raises(ValueError, match="unique"):
        Catalogue.from_dict(data)


def test_recursive_aliases_and_non_mapping_catalogues_fail_at_loading(tmp_path):
    path = tmp_path / "catalogue.yaml"
    for payload in ["heights: &cycle {again: *cycle}", "- not\n- a mapping\n"]:
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            Catalogue.from_yaml(path)


def test_current_catalogue_and_yaml_merge_defaults_keep_the_same_sizes(tmp_path):
    data = yaml.safe_dump(WEB17, sort_keys=False)
    path = tmp_path / "catalogue.yaml"
    path.write_text("base: &base\n" + "\n".join("  "+line for line in data.splitlines())
                    + "\n<<: *base\nname: inherited catalogue\n", encoding="utf-8")
    restored = Catalogue.from_yaml(path)
    assert restored.sizes == Catalogue.default().sizes
    assert restored.name == "inherited catalogue"
