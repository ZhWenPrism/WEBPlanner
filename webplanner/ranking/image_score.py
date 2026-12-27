"""Image-based sac score: one scalar per case summarising sac appearance that the morphometry may miss.

The score is trained to predict how the operator moved away from the chart, either the signed width step of the
implanted size relative to the chart size (``target="width_step"``) or whether the operator oversized
(``target="oversized"``, score = log-odds). In the ranking model it enters only as ``dw_x_image_score``.

Backends
--------
* ``"descriptor"`` (default, NumPy/SciPy/scikit-learn): radiomics-like descriptors of the sac (intensity
  percentiles, surface-to-volume ratio, sphericity, solidity, PCA elongation and flatness, boundary gradient) fed to a
  standardised ridge (``width_step``) or logistic (``oversized``) model.
* ``"cnn"`` (optional, PyTorch imported lazily): a small 3D CNN on a fixed physical-size, sac-centred crop with two
  channels (intensity normalised by the sac median, sac mask) and a minimal training loop.

When the score is used as a ranking feature on the same cases it was trained on, use :meth:`fit_predict_oof` with
patient groups so that every case receives a score from a model that did not see it.
"""
from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from .cnn_score import build_cnn as _build_cnn

from .image_features import (ArrayOrVolume, DESCRIPTOR_NAMES, _as_volume, _paired_volumes,
                             _surface_area, _hull_volume, sac_mask, width_step_target,
                             sac_descriptors, sac_crop)


# --------------------------------------------------------------------------------------------------------------------
# CNN backend (PyTorch imported lazily)
# --------------------------------------------------------------------------------------------------------------------


class SacImageScorer:
    """Scalar sac image score from descriptors (default) or a small 3D CNN.

    Usage: ``F = scorer.extract_many(images, labels)``; ``scorer.fit(F, y)``; ``scorer.predict(F)``. ``extract``
    returns a descriptor vector (``"descriptor"``) or a two-channel crop (``"cnn"``), so large volumes need not be
    held in memory.
    """

    def __init__(self, backend: str = "descriptor", target: str = "width_step", alpha: float = 1.0,
                 crop_shape: Tuple[int, int, int] = (32, 32, 32), crop_mm: float = 20.0, epochs: int = 30,
                 batch_size: int = 8, lr: float = 1e-3, width: int = 8, device: Optional[str] = None, seed: int = 0) -> None:
        if backend not in ("descriptor", "cnn"):
            raise ValueError("backend must be 'descriptor' or 'cnn'")
        if target not in ("width_step", "oversized"):
            raise ValueError("target must be 'width_step' or 'oversized'")
        for name, value in (("epochs", epochs), ("batch_size", batch_size), ("width", width)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        shape = tuple(crop_shape)
        if (len(shape) != 3 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x <= 0
                                   for x in shape)):
            raise ValueError("crop_shape must contain three positive integers")
        for name, value in (("alpha", alpha), ("crop_mm", crop_mm), ("lr", lr)):
            if (isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0
                    or (name != "alpha" and value == 0) or (name == "alpha" and target == "oversized" and value == 0)):
                raise ValueError(f"invalid {name} for the image scorer")
        self.backend, self.target, self.alpha = backend, target, float(alpha)
        self.crop_shape, self.crop_mm = tuple(crop_shape), float(crop_mm)
        self.epochs, self.batch_size, self.lr, self.width = int(epochs), int(batch_size), float(lr), int(width)
        self.device, self.seed = device, int(seed)
        self.model_: Any = None

    # ---------------------------------------------------------------- inputs
    def extract(self, image: ArrayOrVolume, labels: ArrayOrVolume, spacing: Optional[Sequence[float]] = None) -> np.ndarray:
        if self.backend == "descriptor":
            d = sac_descriptors(image, labels, spacing)
            return np.array([d[k] for k in DESCRIPTOR_NAMES], float)
        return sac_crop(image, labels, self.crop_shape, self.crop_mm, spacing)

    def extract_many(self, images: Sequence[ArrayOrVolume], labels: Sequence[ArrayOrVolume]) -> np.ndarray:
        if len(images) != len(labels):
            raise ValueError("images and labels must have the same length")
        return np.stack([self.extract(i, l) for i, l in zip(images, labels)])

    def _y(self, y: Sequence[float]) -> np.ndarray:
        y = np.asarray(y)
        if np.iscomplexobj(y):
            raise ValueError("image-score targets must be real")
        y = np.asarray(y, float)
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError("image-score targets must be a non-empty finite vector")
        return (y > 0).astype(float) if self.target == "oversized" else y

    def _features(self, values: np.ndarray) -> np.ndarray:
        features = np.asarray(values)
        if np.iscomplexobj(features):
            raise ValueError("image-score features must be real")
        features = np.asarray(features, float)
        rank = 2 if self.backend == "descriptor" else 5
        if (features.ndim != rank or any(size == 0 for size in features.shape)
                or not np.isfinite(features).all()
                or (self.backend == "cnn" and np.any(np.abs(features) > np.finfo(np.float32).max))):
            raise ValueError(f"image-score features must be a non-empty finite {rank}D array")
        return features

    # ---------------------------------------------------------------- fit / predict
    def fit(self, F: np.ndarray, y: Sequence[float]) -> "SacImageScorer":
        """``y``: signed width steps of the implanted size relative to the chart (``oversized`` uses ``y > 0``)."""
        F, yy = self._features(F), self._y(y)
        if len(F) != len(yy):
            raise ValueError("F and y must have the same length")
        if self.backend == "descriptor":
            from sklearn.linear_model import LogisticRegression, Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            if self.target == "oversized":
                if len(np.unique(yy)) < 2:
                    raise ValueError("target 'oversized' needs both classes in the training data")
                est = LogisticRegression(C=1.0 / self.alpha, max_iter=1000)
            else:
                est = Ridge(alpha=self.alpha)
            self.model_ = make_pipeline(StandardScaler(), est).fit(F, yy)
        else:
            self.model_ = self._fit_cnn(F, yy)
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("scorer is not fitted")
        F = self._features(F)
        if self.backend == "descriptor":
            if self.target == "oversized":
                return np.asarray(self.model_.decision_function(F), float)
            return np.asarray(self.model_.predict(F), float)
        return self._predict_cnn(F)

    def score_case(self, image: ArrayOrVolume, labels: ArrayOrVolume, spacing: Optional[Sequence[float]] = None) -> float:
        return float(self.predict(self.extract(image, labels, spacing)[None])[0])

    def fit_predict_oof(self, F: np.ndarray, y: Sequence[float], groups: Sequence[Any], n_splits: int = 5,
                        seed: Optional[int] = None) -> np.ndarray:
        """Out-of-fold scores from patient-grouped folds (no case is scored by a model trained on it)."""
        from .grouping import group_kfold

        F, y = np.asarray(F), np.asarray(y)
        self._y(y)
        if F.ndim < 1 or len(F) != len(y) or len(groups) != len(y):
            raise ValueError("F, y and groups must have aligned rows")
        F = self._features(F)
        out = np.full(len(F), np.nan)
        for tr, te in group_kfold(groups, n_splits, self.seed if seed is None else seed):
            clone = SacImageScorer(self.backend, self.target, self.alpha, self.crop_shape, self.crop_mm, self.epochs,
                                   self.batch_size, self.lr, self.width, self.device, self.seed)
            out[te] = clone.fit(F[tr], y[tr]).predict(F[te])
        return out

    # ---------------------------------------------------------------- CNN internals
    def _torch_device(self):
        import torch

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _fit_cnn(self, F: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        from .cnn_score import fit_cnn

        return fit_cnn(F, y, target=self.target, width=self.width, epochs=self.epochs,
                       batch_size=self.batch_size, lr=self.lr, seed=self.seed,
                       device=self._torch_device(), build_network=_build_cnn)

    def _predict_cnn(self, F: np.ndarray) -> np.ndarray:
        from .cnn_score import predict_cnn

        return predict_cnn(self.model_, F, batch_size=self.batch_size, device=self._torch_device())
