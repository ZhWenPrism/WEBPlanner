"""Atomic JSON records with NumPy encoding and strict numeric parsing."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Union

import numpy as np

from .atomic import write_text_atomic

PathLike = Union[str, Path]


class _Encoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(obj: Any, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(obj, indent=2, cls=_Encoder, ensure_ascii=False, allow_nan=False))
    return path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON objects cannot repeat keys")
        result[key] = value
    return result


def _finite_json_float(value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("JSON numbers must be finite")
    return number


def _invalid_json_constant(value):
    raise ValueError("JSON numbers must be finite")


def read_json(path: PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object,
                      parse_float=_finite_json_float, parse_constant=_invalid_json_constant)
