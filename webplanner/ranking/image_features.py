"""Sac intensity descriptors and physical crops for image scoring."""
from __future__ import annotations
from numbers import Integral, Real
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from ..types import LABELS, NECK, SAC, DeviceSize, Volume

DESCRIPTOR_NAMES = ["log_volume_mm3", "surface_to_volume", "sphericity", "solidity", "elongation", "flatness",
                    "major_axis_mm", "int_p10_rel", "int_p90_rel", "int_cv", "sac_bg_contrast", "boundary_gradient"]

ArrayOrVolume = Union[Volume, np.ndarray]


def _as_volume(x: ArrayOrVolume, spacing: Optional[Sequence[float]] = None) -> Volume:
    if isinstance(x, Volume):
        return x
    return Volume(np.asarray(x), tuple(spacing) if spacing is not None else (1.0, 1.0, 1.0))


def _paired_volumes(image, labels, spacing):
    img, lab = _as_volume(image, spacing), _as_volume(labels, spacing)
    if isinstance(image, Volume) and not isinstance(labels, Volume):
        lab = Volume(lab.array, img.spacing, img.origin, img.direction)
    elif isinstance(labels, Volume) and not isinstance(image, Volume):
        img = Volume(img.array, lab.spacing, lab.origin, lab.direction)
    if img.shape != lab.shape:
        raise ValueError("image and labels must share the same shape")
    for field in ("spacing", "origin", "direction"):
        if not np.allclose(getattr(img, field), getattr(lab, field)):
            raise ValueError(f"image and labels must share the same {field}")
    for name, volume in (("image", img), ("labels", lab)):
        if volume.array.dtype.kind not in "biuf" or not np.isfinite(volume.array).all():
            raise ValueError(f"{name} must contain finite real values")
    if not np.isin(lab.array, tuple(LABELS)).all():
        raise ValueError("labels must contain anatomical class IDs from LABELS")
    return img, lab


def sac_mask(labels: ArrayOrVolume) -> np.ndarray:
    lab = labels.array if isinstance(labels, Volume) else np.asarray(labels)
    return np.isin(lab, (SAC, NECK))


def width_step_target(chart: DeviceSize, implanted: DeviceSize, catalogue: Any) -> int:
    """Signed width step from the chart size to the implanted size."""
    return int(catalogue.steps_between(chart, implanted)[0])


def _surface_area(mask: np.ndarray, spacing: Sequence[float]) -> float:
    m = np.pad(mask, 1).astype(np.int8)
    sz, sy, sx = spacing
    face = (sy * sx, sz * sx, sz * sy)
    return float(sum(np.abs(np.diff(m, axis=a)).sum() * face[a] for a in range(3)))


def _hull_volume(boundary_idx: np.ndarray, spacing: Sequence[float]) -> float:
    corners = np.array([[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)])
    pts = np.unique((boundary_idx[:, None, :] + corners[None]).reshape(-1, 3), axis=0) * np.asarray(spacing)
    try:
        return float(ConvexHull(pts).volume)
    except Exception:
        return float("nan")


def sac_descriptors(image: ArrayOrVolume, labels: ArrayOrVolume, spacing: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Intensity and shape descriptors of the sac (labels 1 and 4). Intensities are divided by the sac median so that
    the descriptors do not depend on the scanner's intensity scale."""
    img, lab = _paired_volumes(image, labels, spacing)
    sp = lab.spacing
    m = sac_mask(lab)
    n = int(m.sum())
    if n < 8:
        raise ValueError(f"sac mask has {n} voxels; descriptors need at least 8")
    lo = np.maximum(np.argwhere(m).min(axis=0) - 4, 0)
    hi = np.argwhere(m).max(axis=0) + 5
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))       # sac bounding box with a 4-voxel margin
    m, lab_arr, a = m[box], lab.array[box], img.array[box].astype(float)
    vox = float(np.prod(sp))
    volume = n * vox
    area = _surface_area(m, sp)
    boundary = m & ~ndi.binary_erosion(m)
    bidx = np.argwhere(boundary)
    hull = _hull_volume(bidx, sp)
    solidity = float(min(1.0, volume / hull)) if np.isfinite(hull) and hull > 0 else 1.0

    pts = np.argwhere(m) * np.asarray(sp)
    ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]
    ev = np.maximum(ev, 1e-12)

    inside = a[m]
    med = float(np.median(inside))
    med = med if abs(med) > 1e-12 else 1.0
    shell = ndi.binary_dilation(m, iterations=2) & (lab_arr == 0)
    bg = float(np.median(a[shell])) if shell.any() else 0.0
    grad = np.sqrt(sum(np.gradient(a / med, sp[axis], axis=axis) ** 2
                       for axis in range(3) if a.shape[axis] > 1))
    return {
        "log_volume_mm3": float(np.log(volume)),
        "surface_to_volume": area / volume,
        "sphericity": float(np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area),
        "solidity": solidity,
        "elongation": float(np.sqrt(ev[1] / ev[0])),
        "flatness": float(np.sqrt(ev[2] / ev[0])),
        "major_axis_mm": float(4 * np.sqrt(ev[0])),
        "int_p10_rel": float(np.percentile(inside, 10) / med),
        "int_p90_rel": float(np.percentile(inside, 90) / med),
        "int_cv": float(inside.std() / max(abs(inside.mean()), 1e-12)),
        "sac_bg_contrast": (med - bg) / med,
        "boundary_gradient": float(grad[boundary].mean()),
    }


def sac_crop(image: ArrayOrVolume, labels: ArrayOrVolume, shape: Tuple[int, int, int] = (32, 32, 32),
             extent_mm: float = 20.0, spacing: Optional[Sequence[float]] = None) -> np.ndarray:
    """Two-channel crop ``(2, *shape)`` centred on the sac centroid with a fixed physical extent (so that the CNN sees
    absolute size): channel 0 intensity / sac median (clipped to [0, 3]), channel 1 sac mask."""
    shape = tuple(shape)
    if (len(shape) != 3 or any(isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral) or value <= 0 for value in shape)):
        raise ValueError("crop shape must contain three positive integers")
    if (isinstance(extent_mm, (bool, np.bool_)) or not isinstance(extent_mm, Real)
            or not np.isfinite(extent_mm) or extent_mm <= 0):
        raise ValueError("crop extent_mm must be finite and positive")
    img, lab = _paired_volumes(image, labels, spacing)
    m = sac_mask(lab)
    if not m.any():
        raise ValueError("empty sac mask")
    sp = np.asarray(lab.spacing)
    centre_mm = np.argwhere(m).mean(axis=0) * sp
    axes = [centre_mm[i] + np.linspace(-extent_mm / 2, extent_mm / 2, shape[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=0) / sp[:, None, None, None]
    a = img.array.astype(float)
    med = float(np.median(a[m])) or 1.0
    chan0 = ndi.map_coordinates(a / med, grid, order=1, mode="constant", cval=0.0)
    chan1 = ndi.map_coordinates(m.astype(float), grid, order=1, mode="constant", cval=0.0)
    return np.stack([np.clip(chan0, 0.0, 3.0), chan1]).astype(np.float32)

