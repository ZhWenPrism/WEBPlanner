"""Volume preprocessing: isotropic resampling, aneurysm-centred cropping and intensity normalisation.

The intensity statistics are estimated on the training cases of a fold only (:class:`Preprocessor.fit`) and then
applied unchanged to validation, external and clinical-evaluation cases.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi

from ..types import Volume
from ..utils.io import read_json, write_json


def resample_isotropic(vol: Volume, spacing: float, order: int = 1) -> Volume:
    """Resample to an isotropic grid. Use ``order=0`` for label maps."""
    zoom = np.asarray(vol.spacing) / spacing
    if np.allclose(zoom, 1.0):
        return vol
    source = vol.array.astype(np.float32) if order > 0 and vol.array.dtype.kind in "biu" else vol.array
    arr = ndi.zoom(source, zoom, order=order, mode="nearest", prefilter=order > 1)
    return Volume(arr, (spacing, spacing, spacing), vol.origin, vol.direction)


def crop_cube(vol: Volume, center_mm: Sequence[float], size_mm: float = 40.0, fill: Optional[float] = None) -> Tuple[Volume, np.ndarray]:
    """Cube of ``size_mm`` centred on ``center_mm`` (array frame), padded where it leaves the volume.

    Returns the crop and the index offset of its first voxel in the source volume.
    """
    sp = np.asarray(vol.spacing)
    half = np.round(size_mm / 2 / sp).astype(int)
    c = np.round(np.asarray(center_mm) / sp).astype(int)
    lo, hi = c - half, c + half
    fill = float(vol.array.min()) if fill is None else fill
    out = np.full(tuple(hi - lo), fill, dtype=vol.array.dtype)
    src_lo, src_hi = np.maximum(lo, 0), np.minimum(hi, vol.shape)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    if np.all(src_hi > src_lo):
        out[tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))] = vol.array[tuple(slice(a, b) for a, b in zip(src_lo, src_hi))]
    direction = np.asarray(vol.direction).reshape(3, 3)
    origin_xyz = np.asarray(vol.origin)[::-1] + direction @ (lo * sp)[::-1]
    return Volume(out, vol.spacing, tuple(origin_xyz[::-1]), vol.direction), lo


def uncrop(arr: np.ndarray, offset: np.ndarray, shape: Sequence[int], fill: int = 0) -> np.ndarray:
    """Place a crop back into a volume of ``shape``."""
    out = np.full(tuple(shape), fill, dtype=arr.dtype)
    lo = np.asarray(offset)
    src_lo = np.maximum(-lo, 0)
    dst_lo = np.maximum(lo, 0)
    n = np.minimum(np.asarray(arr.shape) - src_lo, np.asarray(shape) - dst_lo)
    if np.all(n > 0):
        out[tuple(slice(a, a + k) for a, k in zip(dst_lo, n))] = arr[tuple(slice(a, a + k) for a, k in zip(src_lo, n))]
    return out


@dataclass
class Preprocessor:
    """Percentile clipping and z-scoring with statistics from foreground voxels of the training cases."""

    spacing: float = 0.30
    crop_mm: float = 40.0
    lower_percentile: float = 0.5
    upper_percentile: float = 99.5
    clip_low: Optional[float] = None
    clip_high: Optional[float] = None
    mean: Optional[float] = None
    std: Optional[float] = None

    def __post_init__(self):
        for name in ("spacing", "crop_mm", "lower_percentile", "upper_percentile"):
            setattr(self, name, float(getattr(self, name)))
        if not np.isfinite([self.spacing, self.crop_mm]).all() or self.spacing <= 0 or self.crop_mm <= 0:
            raise ValueError("spacing and crop_mm must be finite and positive")
        if not 0 <= self.lower_percentile <= self.upper_percentile <= 100:
            raise ValueError("percentiles must satisfy 0 <= lower <= upper <= 100")
        names = ("clip_low", "clip_high", "mean", "std")
        values = [getattr(self, name) for name in names]
        if all(value is None for value in values):
            return
        if any(value is None for value in values):
            raise ValueError("preprocessing statistics must be complete")
        values = list(map(float, values))
        if not np.isfinite(values).all() or values[0] > values[1] or values[3] <= 0:
            raise ValueError("preprocessing statistics must be finite, ordered and have positive std")
        for name, value in zip(names, values):
            setattr(self, name, value)

    def fit(self, volumes: Iterable[Volume], foreground: Optional[Iterable[np.ndarray]] = None, max_voxels: int = 200_000,
            seed: int = 0) -> "Preprocessor":
        rng = np.random.default_rng(seed)
        samples = []
        pairs = ((vol, None) for vol in volumes) if foreground is None else zip(volumes, foreground, strict=True)
        for vol, mask in pairs:
            a = vol.array.astype(np.float32)
            if not np.isfinite(a).all():
                raise ValueError("training volumes must contain finite voxels")
            if foreground is None:
                m = a > np.percentile(a, 90)
            else:
                mask = np.asarray(mask)
                if mask.shape != a.shape:
                    raise ValueError(f"foreground mask shape {mask.shape} does not match volume shape {a.shape}")
                m = mask > 0
            v = a[m]
            if v.size > max_voxels:
                v = rng.choice(v, max_voxels, replace=False)
            samples.append(v)
        if not samples:
            raise ValueError("no training volume")
        allv = np.concatenate(samples)
        if not allv.size:
            raise ValueError("no foreground voxels in training volumes")
        low, high = (float(x) for x in np.percentile(allv.astype(np.float64), [self.lower_percentile, self.upper_percentile]))
        c = np.clip(allv, low, high)
        mean, std = float(c.mean(dtype=np.float64)), float(c.std(dtype=np.float64) + 1e-8)
        self.clip_low, self.clip_high, self.mean, self.std = low, high, mean, std
        return self

    def transform(self, vol: Volume) -> Volume:
        if self.mean is None:
            raise RuntimeError("Preprocessor.fit must be called on training data first")
        if vol.array.dtype.kind not in "biuf" or not np.isfinite(vol.array).all():
            raise ValueError("volumes must contain finite real voxels before preprocessing")
        v = resample_isotropic(vol, self.spacing, order=1)
        a = np.clip(v.array.astype(np.float64), self.clip_low, self.clip_high)
        a -= self.mean
        a /= self.std
        return Volume(a.astype(np.float32), v.spacing, v.origin, v.direction)

    def transform_labels(self, lab: Volume) -> Volume:
        return resample_isotropic(lab, self.spacing, order=0)

    def save(self, path: Union[str, Path]) -> Path:
        return write_json(asdict(self), path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Preprocessor":
        return cls(**read_json(path))


def aneurysm_seed(vol: Volume, threshold_percentile: float = 99.0) -> np.ndarray:
    """Rough aneurysm centre for the initial crop: the bright blob with the largest inscribed sphere.

    Used only when no manual seed is given; the segmentation network then refines the anatomy.
    """
    a = ndi.gaussian_filter(vol.array.astype(np.float32), 1.0)
    mask = a > np.percentile(a, threshold_percentile)
    dt = ndi.distance_transform_edt(mask, sampling=vol.spacing)
    return np.asarray(np.unravel_index(int(np.argmax(dt)), dt.shape)) * np.asarray(vol.spacing)
