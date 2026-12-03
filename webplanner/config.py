"""Experiment configuration: typed sections loaded from YAML (``configs/``), with command-line overrides.

Example::

    cfg = load_config("configs/experiment/development.yaml", overrides=["ranking.n_splits=10"])
"""
from __future__ import annotations

import copy
from math import isfinite
from numbers import Integral, Real
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union, get_args, get_origin, get_type_hints

import yaml

from .utils.atomic import write_text_atomic


@dataclass
class DataConfig:
    manifest: str = "data/cohort.csv"            # one row per patient: case_id, patient_id, centre, treatment, ...
    image_dir: str = "data/processed/images"
    label_dir: str = "data/processed/labels"
    split_file: str = "data/splits/manifest.json"
    external_centre: str = "Centre 3"
    n_folds: int = 5
    spacing_mm: float = 0.30
    crop_mm: float = 40.0
    seed: int = 2026


@dataclass
class SegmentationConfig:
    backend: str = "nnunet"                     # "nnunet" (nnU-Net v2 3d_fullres) | "native" (webplanner trainer)
    network: str = "residual_unet"              # native backend: residual_unet | unet3d | swin_unetr
    comparators: List[str] = field(default_factory=lambda: ["unet3d", "swin_unetr"])
    nnunet_dataset_id: int = 501
    patch_size: List[int] = field(default_factory=lambda: [128, 128, 128])
    batch_size: int = 2
    epochs: int = 1000
    iterations_per_epoch: int = 250
    learning_rate: float = 1e-2
    weight_decay: float = 3e-5
    deep_supervision: bool = True
    mirror_tta: bool = True
    ensemble_folds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])


@dataclass
class GeometryConfig:
    origin_radius_mm: float = 1.5
    irregular_solidity: float = 0.90
    significant_angulation_deg: float = 60.0
    asymmetry_deg: float = 45.0


@dataclass
class DeploymentConfigSection:
    catalogue: str = "configs/device/web17_sl.yaml"
    elongation_k: float = 0.45                  # refitted on development patients with post-deployment VasoCT
    n_angles: int = 96
    n_levels: int = 60


@dataclass
class RankingConfig:
    l2_grid: List[float] = field(default_factory=lambda: [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    n_splits: int = 5
    selection_metric: str = "log_loss"
    top_k: int = 3
    review_quantile: float = 0.20
    image_score_backend: str = "descriptor"     # descriptor | cnn


@dataclass
class EvaluationConfig:
    n_bootstrap: int = 4000
    alpha: float = 0.05
    prespecified_subgroups: List[str] = field(default_factory=lambda: ["simple_case"])
    exploratory_subgroups: List[str] = field(default_factory=lambda: ["location", "ruptured", "device_width", "angulated", "irregular"])


@dataclass
class Config:
    experiment: str = "development"
    output_dir: str = "outputs"
    seed: int = 2026
    data: DataConfig = field(default_factory=DataConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    deployment: DeploymentConfigSection = field(default_factory=DeploymentConfigSection)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))
        return path


def _typed_value(value, annotation, name):
    if get_origin(annotation) is list:
        if not isinstance(value, list):
            raise ValueError(f"configuration {name} must be a list")
        return [_typed_value(item, get_args(annotation)[0], f"{name}[{i}]")
                for i, item in enumerate(value)]
    if annotation is bool and isinstance(value, bool):
        return value
    if annotation is str and isinstance(value, str):
        return value
    if annotation is int and isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if annotation is float and isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    raise ValueError(f"configuration {name} must match its declared {annotation.__name__} type")


def _merge(dc: Any, values: Dict[str, Any]) -> Any:
    hints = get_type_hints(type(dc))
    for f in fields(dc):
        if f.name not in values:
            continue
        cur, new = getattr(dc, f.name), values[f.name]
        if is_dataclass(cur):
            if not isinstance(new, dict):
                raise ValueError(f"configuration section {f.name!r} must be a mapping")
            _merge(cur, new)
        else:
            setattr(dc, f.name, _typed_value(new, hints[f.name], f"{type(dc).__name__}.{f.name}"))
    unknown = set(values) - {f.name for f in fields(dc)}
    if unknown:
        raise KeyError(f"unknown configuration keys in {type(dc).__name__}: {sorted(unknown)}")
    return dc


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in keys:
                    raise ValueError(f"duplicate configuration key: {key!r}")
                keys.add(key)
            except TypeError as exc:
                raise ValueError("configuration keys must be hashable") from exc
        return super().construct_mapping(node, deep=deep)


def _read_yaml(text):
    value = yaml.load(text, Loader=_ConfigLoader)

    def check(node, active):
        if not isinstance(node, (dict, list)):
            return
        if id(node) in active:
            raise ValueError("configuration must not contain recursive aliases")
        active.add(id(node))
        for child in node.values() if isinstance(node, dict) else node:
            check(child, active)
        active.remove(id(node))

    check(value, set())
    return value


def _load_yaml_with_bases(path: Path, stack: tuple[Path, ...] = ()) -> Dict[str, Any]:
    path = path.resolve()
    if path in stack:
        raise ValueError("cyclic configuration defaults: " + " -> ".join(str(p) for p in (*stack, path)))
    d = _read_yaml(path.read_text(encoding="utf-8"))
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: configuration must be a mapping")
    bases = d.pop("defaults", [])
    if not isinstance(bases, list) or any(not isinstance(b, str) or not b.strip() for b in bases):
        raise ValueError(f"{path}: defaults must be a list of non-empty paths")
    merged: Dict[str, Any] = {}
    for b in bases:
        merged = _deep_update(merged, _load_yaml_with_bases((path.parent / b).resolve(), (*stack, path)))
    return _deep_update(merged, d)


def _deep_update(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_overrides(overrides: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in overrides:
        key, separator, raw = item.partition("=")
        node = out
        parts = key.strip().split(".")
        if not separator or any(not part for part in parts):
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"override {item!r} traverses a non-mapping value")
        node[parts[-1]] = _read_yaml(raw)
    return out


def load_config(path: Optional[Union[str, Path]] = None, overrides: Sequence[str] = ()) -> Config:
    """Defaults, then the YAML file (with its ``defaults:`` chain), then ``key.sub=value`` overrides."""
    values: Dict[str, Any] = _load_yaml_with_bases(Path(path)) if path else {}
    values = _deep_update(values, parse_overrides(overrides))
    return _merge(Config(), values)
