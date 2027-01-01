"""Packing, choice resolution and the masked conditional-logit objective."""
from __future__ import annotations

from numbers import Integral
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from ..types import DeviceSize
from .candidates import CandidateSet


ChosenLike = Optional[Sequence[Union[int, DeviceSize, None]]]


def resolve_chosen(sets: Sequence[CandidateSet], chosen: ChosenLike = None) -> np.ndarray:
    """Chosen indices from ints, ``DeviceSize`` objects, or (``chosen=None``) ``CandidateSet.chosen_index``."""
    if chosen is None:
        chosen = [cs.chosen_index for cs in sets]
    if len(chosen) != len(sets):
        raise ValueError(f"{len(chosen)} chosen entries for {len(sets)} candidate sets")
    out = np.empty(len(sets), int)
    for i, (cs, c) in enumerate(zip(sets, chosen)):
        if c is None:
            raise ValueError(f"case {cs.case_id}: no chosen (implanted) size")
        if isinstance(c, DeviceSize):
            idx = cs.index_of(c)
        elif isinstance(c, Integral) and not isinstance(c, bool):
            idx = int(c)
        else:
            raise ValueError(f"case {cs.case_id}: chosen index must be an integer")
        if not 0 <= idx < cs.n_sizes:
            raise ValueError(f"case {cs.case_id}: chosen index {idx} out of range")
        out[i] = idx
    return out


def pack(sets: Sequence[CandidateSet]) -> Tuple[np.ndarray, np.ndarray]:
    """Pad candidate sets to ``X (n, m, p)`` and ``mask (n, m)``; padded rows are zero and masked out."""
    if not sets:
        raise ValueError("no candidate sets")
    names = sets[0].names
    for cs in sets:
        if cs.names != names:
            raise ValueError(f"case {cs.case_id}: feature names differ from the first candidate set")
    n, m, p = len(sets), max(cs.n_sizes for cs in sets), len(names)
    X = np.zeros((n, m, p))
    mask = np.zeros((n, m), bool)
    for i, cs in enumerate(sets):
        X[i, :cs.n_sizes] = cs.X
        mask[i, :cs.n_sizes] = cs.feasible
    return X, mask


def penalised_nll(beta: np.ndarray, X: np.ndarray, mask: np.ndarray, chosen: np.ndarray, l2: float) -> Tuple[float, np.ndarray]:
    """``(f, grad)`` with ``f = -sum_i log P(chosen_i | x_i) + (l2 / 2) ||beta||^2``; log-sum-exp stabilised."""
    rows = np.arange(X.shape[0])
    U = np.where(mask, X @ beta, -np.inf)
    umax = U.max(axis=1, keepdims=True)
    E = np.exp(U - umax)
    S = E.sum(axis=1, keepdims=True)
    log_z = umax[:, 0] + np.log(S[:, 0])
    P = E / S
    f = -float(np.sum(U[rows, chosen] - log_z)) + 0.5 * l2 * float(beta @ beta)
    g = -(X[rows, chosen] - np.einsum("nm,nmp->np", P, X)).sum(axis=0) + l2 * beta
    return f, g


def _softmax_masked(u: np.ndarray, mask: np.ndarray) -> np.ndarray:
    u = np.where(mask, u, -np.inf)
    e = np.exp(u - u.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
