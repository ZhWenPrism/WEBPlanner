"""Export cases to the nnU-Net v2 raw dataset layout, with our patient-level folds as ``splits_final.json``.

Layout written under ``out_dir`` (normally ``$nnUNet_raw``)::

    DatasetXXX_Name/
        imagesTr/<case>_0000.nii.gz
        labelsTr/<case>.nii.gz
        dataset.json
        splits_final.json          (only when folds are given)

nnU-Net reads ``splits_final.json`` from ``$nnUNet_preprocessed/DatasetXXX_Name/``; pass ``preprocessed_dir`` to
write it there as well, or copy it after ``nnUNetv2_plan_and_preprocess``. Folds must be defined at patient level
(see ``webplanner.data.splits``); this function checks that the supplied case IDs exist and do not overlap.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..types import LABELS, Volume
from ..utils.io import save_volume, write_json

NNUNET_LABELS: Dict[str, int] = {name: value for value, name in sorted(LABELS.items())}


def _check_folds(folds: Sequence[Dict[str, Sequence[str]]], case_ids: Sequence[str]) -> List[Dict[str, List[str]]]:
    known = set(case_ids)
    if not folds:
        raise ValueError("folds must contain at least one train/val split")
    out = []
    for i, fold in enumerate(folds):
        train, val = [str(c) for c in fold["train"]], [str(c) for c in fold["val"]]
        if len(set(train)) != len(train) or len(set(val)) != len(val):
            raise ValueError(f"fold {i}: duplicate case ids within train or val")
        unknown = (set(train) | set(val)) - known
        if unknown:
            raise ValueError(f"fold {i}: unknown case ids {sorted(unknown)[:5]}")
        overlap = set(train) & set(val)
        if overlap:
            raise ValueError(f"fold {i}: cases in both train and val {sorted(overlap)[:5]}")
        if not train or not val:
            raise ValueError(f"fold {i}: train and val must each contain at least one case")
        out.append({"train": train, "val": val})
    return out


def _filename_part(value: str, field: str) -> str:
    if (not value or value in {".", ".."} or value.endswith((" ", "."))
            or any(c in '/\\:*?"<>|' or ord(c) < 32 for c in value)
            or PureWindowsPath(value).is_reserved()):
        raise ValueError(f"{field} must be a safe filename component")
    return value


def export_nnunet_dataset(cases: Sequence[Tuple[str, Volume, Volume]], out_dir: Union[str, Path], dataset_id: int = 501,
                          dataset_name: str = "WEBPlanner", folds: Optional[Sequence[Dict[str, Sequence[str]]]] = None,
                          preprocessed_dir: Optional[Union[str, Path]] = None, file_ending: str = ".nii.gz") -> Path:
    """Write ``cases`` (``(case_id, image, label)``) in nnU-Net v2 raw format; returns the dataset folder.

    Images are stored as float32, labels as uint8 with the WEBPlanner label map; image and label must share shape
    and physical grid. ``folds`` is a list of ``{"train": [...], "val": [...]}`` with case ids.
    """
    if isinstance(dataset_id, bool) or not isinstance(dataset_id, Integral) or not 1 <= dataset_id <= 999:
        raise ValueError("nnU-Net dataset ids are 1 to 999")
    _filename_part(dataset_name, "dataset_name")
    if not file_ending.startswith("."):
        raise ValueError("file_ending must start with a dot")
    _filename_part(file_ending, "file_ending")
    folder = f"Dataset{int(dataset_id):03d}_{dataset_name}"
    root = Path(out_dir) / folder
    images_dir, labels_dir = root / "imagesTr", root / "labelsTr"
    ids = [_filename_part(str(case_id), "case_id") for case_id, _, _ in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids")
    if len({case_id.casefold() for case_id in ids}) != len(ids):
        raise ValueError("case ids collide on case-insensitive filesystems")
    splits = _check_folds(folds, ids) if folds is not None else None
    valid = np.asarray(sorted(LABELS), dtype=np.int64)
    for case_id, image, label in cases:
        values = image.array
        if (not values.size or values.dtype.kind not in "biuf" or not np.isfinite(values).all()
                or np.any(np.abs(values) > np.finfo(np.float32).max)):
            raise ValueError(f"{case_id}: image must contain non-empty finite float32-representable values")
        if image.shape != label.shape:
            raise ValueError(f"{case_id}: image {image.shape} and label {label.shape} differ")
        for field in ("spacing", "origin", "direction"):
            if not np.allclose(getattr(image, field), getattr(label, field)):
                raise ValueError(f"{case_id}: image and label {field} differ")
        values = np.unique(label.array)
        if not np.isin(values, valid).all():
            raise ValueError(f"{case_id}: label values {values.tolist()} outside {valid.tolist()}")
    for case_id, image, label in cases:
        save_volume(Volume(image.array.astype(np.float32), image.spacing, image.origin, image.direction),
                    images_dir / f"{case_id}_0000{file_ending}")
        save_volume(Volume(label.array.astype(np.uint8), image.spacing, image.origin, image.direction),
                    labels_dir / f"{case_id}{file_ending}")
    write_json({"name": dataset_name,
                "description": "WEBPlanner four-class anatomy segmentation of 3D rotational angiography",
                "channel_names": {"0": "3DRA"}, "labels": NNUNET_LABELS, "numTraining": len(ids),
                "file_ending": file_ending}, root / "dataset.json")
    if splits is not None:
        write_json(splits, root / "splits_final.json")
        if preprocessed_dir is not None:
            write_json(splits, Path(preprocessed_dir) / folder / "splits_final.json")
    return root
