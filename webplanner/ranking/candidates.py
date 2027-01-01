"""Validated per-case device candidates and their serialized representation."""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..types import DeviceSize


@dataclass
class CandidateSet:
    """Feature rows of all catalogue sizes for one case."""

    case_id: str
    sizes: List[DeviceSize]
    X: np.ndarray                      # (n_sizes, p)
    feasible: np.ndarray               # (n_sizes,) bool, C(x)
    names: List[str]
    chosen_index: Optional[int] = None
    chart_index: Optional[int] = None
    patient_id: Optional[str] = None
    centre: Optional[str] = None
    fallback: bool = False             # True when no width covers the neck and the widest sizes were used
    info: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        X = np.asarray(self.X)
        feasible = np.asarray(self.feasible)
        if X.dtype.kind not in "biuf" or not np.isfinite(X).all():
            raise ValueError("candidate features must be finite real numbers")
        if feasible.dtype.kind not in "biuf" or not np.all((feasible == 0) | (feasible == 1)):
            raise ValueError("feasible mask must contain only booleans or binary numbers")
        if (not self.names or any(not isinstance(name, str) or not name.strip() for name in self.names)
                or len(set(self.names)) != len(self.names)):
            raise ValueError("candidate feature names must be non-empty and unique")
        self.X = np.asarray(X, float)
        self.feasible = np.asarray(feasible, bool)
        if self.X.shape != (len(self.sizes), len(self.names)):
            raise ValueError(f"X has shape {self.X.shape}, expected {(len(self.sizes), len(self.names))}")
        if self.feasible.shape != (len(self.sizes),):
            raise ValueError("feasible mask must have one entry per size")
        if not self.feasible.any():
            raise ValueError(f"case {self.case_id}: empty feasible set")
        for name in ("chosen_index", "chart_index"):
            index = getattr(self, name)
            if index is not None and (isinstance(index, (bool, np.bool_))
                                      or not isinstance(index, Integral) or not 0 <= index < len(self.sizes)):
                raise ValueError(f"{name} must be an integer within the candidate catalogue")

    @property
    def n_sizes(self) -> int:
        return len(self.sizes)

    def index_of(self, size: DeviceSize) -> int:
        for i, s in enumerate(self.sizes):
            if abs(s.width - size.width) < 1e-6 and abs(s.height - size.height) < 1e-6:
                return i
        raise KeyError(f"{size.label} is not a candidate size of case {self.case_id}")

    @property
    def chosen(self) -> Optional[DeviceSize]:
        return None if self.chosen_index is None else self.sizes[self.chosen_index]

    def select(self, names: Sequence[str]) -> "CandidateSet":
        """Copy restricted to a subset of feature columns (for ablations)."""
        cols = [self.names.index(n) for n in names]
        return CandidateSet(self.case_id, list(self.sizes), self.X[:, cols].copy(), self.feasible.copy(), list(names),
                            self.chosen_index, self.chart_index, self.patient_id, self.centre, self.fallback, dict(self.info))

    def to_dict(self) -> Dict[str, Any]:
        return {"case_id": self.case_id, "sizes": [[s.family, s.width, s.height] for s in self.sizes],
                "X": self.X.tolist(), "feasible": self.feasible.tolist(), "names": list(self.names),
                "chosen_index": self.chosen_index, "chart_index": self.chart_index, "patient_id": self.patient_id,
                "centre": self.centre, "fallback": bool(self.fallback), "info": dict(self.info)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CandidateSet":
        sizes = [DeviceSize(float(w), float(h), str(f)) for f, w, h in d["sizes"]]
        return cls(str(d["case_id"]), sizes, d["X"], d["feasible"], list(d["names"]),
                   d.get("chosen_index"), d.get("chart_index"), d.get("patient_id"), d.get("centre"),
                   bool(d.get("fallback", False)), dict(d.get("info", {})))
