"""Conditional-logit artifact encoding and validation."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np


def encode_ranker(model) -> Dict[str, Any]:
    if model.beta_ is None:
        raise RuntimeError("model is not fitted")
    return {"model": "ConditionalLogit", "l2": model.l2, "standardize": model.standardize, "max_iter": model.max_iter,
            "tol": model.tol, "infeasible_chosen": model.infeasible_chosen, "names": list(model.names_),
            "beta": model.beta_.tolist(), "mean": model.mean_.tolist(), "scale": model.scale_.tolist(),
            "n_cases": model.n_cases_, "n_iter": model.n_iter_, "converged": model.converged_,
            "n_added_chosen": model.n_added_chosen_}


def decode_ranker(data: Dict[str, Any], model_type):
    m = model_type(l2=data["l2"], standardize=data["standardize"], max_iter=data["max_iter"], tol=data["tol"],
            infeasible_chosen=data.get("infeasible_chosen", "add"))
    names = list(data["names"])
    if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("ranker feature names must be non-empty and unique")
    arrays = {}
    for name in ("beta", "mean", "scale"):
        value = np.asarray(data[name])
        if (value.shape != (len(names),) or value.dtype.kind not in "biuf"
                or not np.isfinite(value).all()):
            raise ValueError(f"ranker {name} must be a finite vector aligned with feature names")
        arrays[name] = np.array(value, dtype=float, copy=True)
    if np.any(arrays["scale"] <= 0):
        raise ValueError("ranker scales must be positive")
    m.names_ = names
    m.beta_, m.mean_, m.scale_ = arrays["beta"], arrays["mean"], arrays["scale"]
    m.n_cases_ = int(data.get("n_cases", 0))
    m.n_iter_ = int(data.get("n_iter", 0))
    m.converged_ = bool(data.get("converged", True))
    m.n_added_chosen_ = int(data.get("n_added_chosen", 0))
    return m
