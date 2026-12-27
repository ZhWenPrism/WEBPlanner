"""Patient identifiers and reproducible grouped folds."""
from __future__ import annotations
from numbers import Integral
from typing import Any, List, Sequence, Tuple
import numpy as np

def _group_vector(values, n_cases=None, name="groups") -> np.ndarray:
    array = np.asarray(values, dtype=object)
    if array.ndim != 1 or not array.size or (n_cases is not None and len(array) != n_cases):
        raise ValueError(f"{name} must contain one identifier per candidate set")
    if any(value is None or not str(value).strip()
           or (isinstance(value, (float, np.floating)) and not np.isfinite(value)) for value in array):
        raise ValueError(f"{name} must contain a non-missing identifier for every case")
    return array.copy()


def check_no_overlap(groups: Sequence[Any], train: np.ndarray, test: np.ndarray) -> None:
    """Raise ``AssertionError`` when a patient (group) has cases on both sides of a split."""
    g = np.asarray(groups, dtype=object)
    shared = set(g[train].tolist()) & set(g[test].tolist())
    if shared:
        raise AssertionError(f"patients in both train and test: {sorted(map(str, shared))[:5]}")


def group_kfold(groups: Sequence[Any], n_splits: int = 5, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Patient-grouped K-fold with shuffled group order.

    Groups are permuted with ``seed``, ordered by size (largest first, stable) and each is assigned to the fold with
    the fewest cases, as in scikit-learn's ``GroupKFold`` but reproducibly shuffled and independent of its version.
    """
    g = _group_vector(groups)
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, Integral):
        raise ValueError("n_splits must be an integer")
    n_splits = int(n_splits)
    uniq, inv, counts = np.unique(g.astype(str), return_inverse=True, return_counts=True)
    if n_splits < 2 or n_splits > len(uniq):
        raise ValueError(f"n_splits={n_splits} needs 2 <= n_splits <= number of groups ({len(uniq)})")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    order = perm[np.argsort(-counts[perm], kind="stable")]
    fold_of_group = np.empty(len(uniq), int)
    load = np.zeros(n_splits, int)
    for gi in order:
        k = int(np.argmin(load))
        fold_of_group[gi] = k
        load[k] += counts[gi]
    fold = fold_of_group[inv]
    splits = []
    for k in range(n_splits):
        test = np.where(fold == k)[0]
        train = np.where(fold != k)[0]
        check_no_overlap(g, train, test)
        splits.append((train, test))
    return splits

