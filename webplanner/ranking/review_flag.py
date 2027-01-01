"""Expert-review flag: cases whose top-1 probability is below tau.

``tau`` is the ``quantile`` (default 0.2) of the top-1 probabilities obtained in development cross-validation
(out-of-fold predictions), so that about 20% of development cases are flagged. It is fixed before the model is
applied to external data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Sequence, Union

import numpy as np

from ..utils.io import read_json, write_json


def _probabilities(values):
    raw = np.asarray(values)
    if raw.dtype.kind not in "biuf" or not np.all((0.0 <= raw) & (raw <= 1.0)):
        raise ValueError("top-1 probabilities must be real values in [0, 1]")
    return np.asarray(raw, float)


def _unit_interval(value, name):
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "biuf" or not 0.0 <= raw <= 1.0:
        raise ValueError(f"{name} must be a real scalar in [0, 1]")
    return float(raw)


def fit_tau(top1_probs: Sequence[float], quantile: float = 0.2) -> float:
    """``numpy.quantile`` (linear interpolation) of the development top-1 probabilities."""
    p = _probabilities(top1_probs)
    if p.ndim != 1 or p.size == 0 or not np.all((0.0 <= p) & (p <= 1.0)):
        raise ValueError("top-1 probabilities must be a non-empty vector with values in [0, 1]")
    quantile = _unit_interval(quantile, "quantile")
    return float(np.quantile(p, quantile))


def flag(p_top1: Union[float, Sequence[float], np.ndarray], tau: float) -> Union[bool, np.ndarray]:
    """True when the top-1 probability is strictly below ``tau`` (scalar in, bool out; array in, bool array out)."""
    p = _probabilities(p_top1)
    tau = _unit_interval(tau, "tau")
    out = p < tau
    return bool(out) if out.ndim == 0 else out


@dataclass
class ReviewFlag:
    tau: float
    quantile: float = 0.2
    n_development: int = 0
    source: str = "development cross-validation (out-of-fold top-1 probabilities)"

    def __post_init__(self):
        self.tau = _unit_interval(self.tau, "tau")
        self.quantile = _unit_interval(self.quantile, "quantile")
        if (isinstance(self.n_development, (bool, np.bool_))
                or not isinstance(self.n_development, Integral) or self.n_development < 0):
            raise ValueError("n_development must be a non-negative integer")
        self.n_development = int(self.n_development)

    @classmethod
    def fit(cls, top1_probs: Sequence[float], quantile: float = 0.2) -> "ReviewFlag":
        return cls(fit_tau(top1_probs, quantile), float(quantile), int(len(top1_probs)))

    def __call__(self, p_top1: Union[float, Sequence[float], np.ndarray]) -> Union[bool, np.ndarray]:
        return flag(p_top1, self.tau)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReviewFlag":
        return cls(d["tau"], d.get("quantile", 0.2), d.get("n_development", 0),
                   str(d.get("source", cls.source)))

    def save(self, path: Union[str, Path]) -> Path:
        return write_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ReviewFlag":
        return cls.from_dict(read_json(path))
