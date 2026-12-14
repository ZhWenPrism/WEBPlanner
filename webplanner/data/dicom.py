"""Reading reconstructed 3D-RA volumes from DICOM.

Philips workstations export 3D-RA reconstructions either as a stack of single-frame images or as one multi-frame
(enhanced) object. Both are handled: slices are ordered along the slice normal, rescale slope and intercept are
applied and the spacing is taken from the pixel spacing and the slice positions.

Only technical attributes are read. Patient identifiers are never returned or logged.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from ..types import Volume

TECHNICAL_TAGS = ("Modality", "SeriesDescription", "Manufacturer", "ManufacturerModelName", "Rows", "Columns", "NumberOfFrames")


@dataclass
class SeriesInfo:
    series_uid: str
    description: str
    modality: str
    model: str
    n_files: int
    n_frames: int
    rows: int
    columns: int


def _read(path: Path, stop_before_pixels: bool = True):
    import pydicom

    return pydicom.dcmread(str(path), stop_before_pixels=stop_before_pixels, force=True)


def _image_series_uid(ds) -> str | None:
    uid = getattr(ds, "SeriesInstanceUID", None)
    if not uid:
        return None
    try:
        _positive_count(getattr(ds, "Rows", 0), "Rows")
        _positive_count(getattr(ds, "Columns", 0), "Columns")
        _positive_count(getattr(ds, "NumberOfFrames", 1), "NumberOfFrames")
    except ValueError:
        return None
    return str(uid)


def _scan_series(folder):
    groups = defaultdict(list)
    invalid_series = set()
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file():
            continue
        try:
            dataset = _read(path)
        except Exception:
            continue
        uid = _image_series_uid(dataset)
        if uid is None:
            series_uid = getattr(dataset, "SeriesInstanceUID", None)
            if series_uid and (hasattr(dataset, "Rows") or hasattr(dataset, "Columns")):
                invalid_series.add(str(series_uid))
        else:
            header = SeriesInfo(uid, str(getattr(dataset, "SeriesDescription", "")),
                                str(getattr(dataset, "Modality", "")),
                                str(getattr(dataset, "ManufacturerModelName", "")), 1,
                                _positive_count(getattr(dataset, "NumberOfFrames", 1), "NumberOfFrames"),
                                int(dataset.Rows), int(dataset.Columns))
            groups[uid].append((path, header))
    return groups, invalid_series


def _series_info(groups):
    out = []
    for uid, entries in groups.items():
        ds = entries[0][1]
        frames = sum(item.n_frames for _, item in entries)
        out.append(SeriesInfo(uid, ds.description, ds.modality, ds.model, len(entries), frames,
                              ds.rows, ds.columns))
    return out


def list_series(folder: Union[str, Path]) -> List[SeriesInfo]:
    """Technical summary of every series in a folder (recursive)."""
    return _series_info(_scan_series(folder)[0])


def _best_series(series, min_slices, keywords):
    candidates = []
    for item in series:
        count = item.n_files if item.n_frames <= 1 else item.n_frames
        score = count + 1000 * any(word.lower() in item.description.lower() for word in keywords) + 500 * (item.rows == item.columns)
        if count >= min_slices:
            candidates.append((score, item.series_uid))
    return max(candidates)[1] if candidates else None


def find_3dra_series(folder: Union[str, Path], min_slices: int = 64, keywords=("3D", "3DRA", "XperCT", "Prop")) -> Optional[str]:
    """Series UID of the most likely 3D-RA reconstruction (a volume, not a rotational projection run)."""
    return _best_series(list_series(folder), min_slices, keywords)


def _positive_count(value, name):
    try:
        result = int(value)
        valid = float(value) == result
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"DICOM {name} must be a positive integer") from error
    if isinstance(value, (bool, np.bool_)) or result < 1 or not valid:
        raise ValueError(f"DICOM {name} must be a positive integer")
    return result


def _pixel_frames(ds, multiframe=False):
    rows = _positive_count(getattr(ds, "Rows", 0), "Rows")
    columns = _positive_count(getattr(ds, "Columns", 0), "Columns")
    count = _positive_count(getattr(ds, "NumberOfFrames", 1), "NumberOfFrames")
    if _positive_count(getattr(ds, "SamplesPerPixel", 1), "SamplesPerPixel") != 1:
        raise ValueError("DICOM volume loading requires monochrome pixels")
    if not multiframe and count != 1:
        raise ValueError("DICOM stacks require single-frame instances")
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    frames = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if shared is not None and len(shared) != 1:
        raise ValueError("DICOM shared functional groups must contain exactly one item")
    if frames is not None and len(frames) != count:
        raise ValueError("DICOM per-frame groups must match NumberOfFrames")
    array = np.asarray(ds.pixel_array)
    if multiframe and count == 1 and array.ndim == 2:
        array = array[None]
    expected = (count, rows, columns) if multiframe else (rows, columns)
    if array.shape != expected:
        raise ValueError("DICOM pixel dimensions must match the frame count, Rows and Columns")
    return array


def _rescale(ds, arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if not arr.size or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError("DICOM pixels must be non-empty finite real values")
    try:
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    except (TypeError, ValueError) as error:
        raise ValueError("DICOM rescale parameters must be finite numbers") from error
    if not np.isfinite(slope) or not np.isfinite(intercept):
        raise ValueError("DICOM rescale parameters must be finite numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        values = (arr.astype(np.float64) * slope + intercept).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("DICOM rescaled pixels must be finite float32 values")
    return values


def load_3dra_series(folder: Union[str, Path], series_uid: Optional[str] = None) -> Volume:
    """Load a reconstructed 3D-RA volume as a :class:`Volume` with arrays ``(z, y, x)``."""
    folder = Path(folder)
    groups, invalid_series = _scan_series(folder)
    series_uid = series_uid or _best_series(_series_info(groups), 64, ("3D", "3DRA", "XperCT", "Prop"))
    if series_uid is None:
        raise FileNotFoundError(f"no volumetric series found under {folder}")
    if series_uid in invalid_series:
        raise ValueError("selected DICOM image series contains invalid image dimensions or frame counts")
    entries = groups.get(series_uid, ())
    if not entries:
        raise FileNotFoundError("requested DICOM image series was not found")
    dss = [_read(path, stop_before_pixels=False) for path, _ in entries]
    if len(dss) == 1 and (int(getattr(dss[0], "NumberOfFrames", 1) or 1) > 1
                          or hasattr(dss[0], "PerFrameFunctionalGroupsSequence")):
        return _load_multiframe(dss[0])
    return _load_stack(dss)


def _direction(orientation) -> np.ndarray:
    iop = np.asarray(orientation, dtype=float)
    if iop.shape != (6,) or not np.isfinite(iop).all():
        raise ValueError("DICOM orientation must contain six finite direction cosines")
    row, column = iop[:3], iop[3:]
    if (not np.isclose(np.linalg.norm(row), 1, rtol=0, atol=1e-4)
            or not np.isclose(np.linalg.norm(column), 1, rtol=0, atol=1e-4)
            or not np.isclose(row @ column, 0, rtol=0, atol=1e-4)):
        raise ValueError("DICOM orientation must have orthonormal row and column directions")
    row = row / np.linalg.norm(row)
    column = column - (column @ row) * row
    column = column / np.linalg.norm(column)
    return np.column_stack((row, column, np.cross(row, column)))


def _consistent_planes(orientations, pixel_spacings):
    directions = [_direction(value) for value in orientations]
    spacings = [np.asarray(value, dtype=float) for value in pixel_spacings]
    if any(value.shape != (2,) or not np.isfinite(value).all() or np.any(value <= 0) for value in spacings):
        raise ValueError("DICOM pixel spacing must contain two positive finite values")
    if (any(not np.allclose(value, directions[0], rtol=0, atol=1e-4) for value in directions[1:])
            or any(not np.allclose(value, spacings[0], rtol=1e-4, atol=1e-5) for value in spacings[1:])):
        raise ValueError("DICOM planes must share one orientation and pixel spacing")
    return directions[0], spacings[0]


def _regular_grid(positions, direction, fallback_spacing):
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.isfinite(positions).all():
        raise ValueError("DICOM positions must contain one finite three-vector per plane")
    offsets = positions @ direction[:, 2]
    order = np.argsort(offsets, kind="stable")
    ordered, offsets = positions[order], offsets[order]
    if len(order) > 1:
        gaps = np.diff(offsets)
        dz = float(np.median(gaps))
        if np.any(gaps <= 0) or not np.allclose(gaps, dz, rtol=1e-4, atol=1e-3):
            raise ValueError("DICOM planes must be distinct and regularly spaced")
        expected = ordered[0] + (offsets - offsets[0])[:, None] * direction[:, 2]
        if not np.allclose(ordered, expected, rtol=0, atol=1e-3):
            raise ValueError("DICOM in-plane offsets cannot be represented by an orthogonal volume")
    else:
        dz = float(fallback_spacing)
        if not np.isfinite(dz) or dz <= 0:
            raise ValueError("DICOM slice spacing must be positive and finite")
    return order, dz, tuple(reversed(ordered[0]))


def _load_stack(dss) -> Volume:
    direction, pixel_spacing = _consistent_planes(
        [getattr(ds, "ImageOrientationPatient", ()) for ds in dss],
        [getattr(ds, "PixelSpacing", ()) for ds in dss])
    order, dz, origin = _regular_grid(
        [getattr(ds, "ImagePositionPatient", ()) for ds in dss], direction,
        getattr(dss[0], "SpacingBetweenSlices", getattr(dss[0], "SliceThickness", 1.0)))
    arr = np.stack([_rescale(dss[index], _pixel_frames(dss[index])) for index in order])
    return Volume(arr, (dz, *pixel_spacing), origin, tuple(direction.ravel()))


def _group_item(shared, frame, name):
    shared_sequence = getattr(shared, name, None)
    frame_sequence = getattr(frame, name, None)
    if shared_sequence is not None and frame_sequence is not None:
        raise ValueError(f"DICOM {name} cannot be both shared and per-frame")
    sequence = frame_sequence if frame_sequence is not None else shared_sequence
    if sequence is None:
        return None
    if len(sequence) != 1:
        raise ValueError(f"DICOM {name} must contain exactly one item")
    return sequence[0]


def _load_multiframe(ds) -> Volume:
    arr = _pixel_frames(ds, multiframe=True)
    shared = next(iter(getattr(ds, "SharedFunctionalGroupsSequence", ())), None)
    frames = list(getattr(ds, "PerFrameFunctionalGroupsSequence", ())) or [None] * len(arr)
    transformed = []
    for index, frame in enumerate(frames):
        transform = _group_item(shared, frame, "PixelValueTransformationSequence")
        if transform is not None and (not hasattr(transform, "RescaleSlope") or not hasattr(transform, "RescaleIntercept")):
            raise ValueError("DICOM pixel transformations require slope and intercept")
        transformed.append(_rescale(ds if transform is None else transform, arr[index]))
    arr = np.stack(transformed)
    orientation_groups = [_group_item(shared, frame, "PlaneOrientationSequence") for frame in frames]
    measure_groups = [_group_item(shared, frame, "PixelMeasuresSequence") for frame in frames]
    direction, pixel_spacing = _consistent_planes(
        [getattr(group, "ImageOrientationPatient", getattr(ds, "ImageOrientationPatient", (1, 0, 0, 0, 1, 0)))
         for group in orientation_groups],
        [getattr(group, "PixelSpacing", getattr(ds, "PixelSpacing", (1., 1.))) for group in measure_groups])
    measure = measure_groups[0]
    thickness = getattr(measure, "SliceThickness", getattr(ds, "SliceThickness", pixel_spacing[0]))
    fallback = getattr(measure, "SpacingBetweenSlices", getattr(ds, "SpacingBetweenSlices", thickness))
    positions = [getattr(_group_item(shared, frame, "PlanePositionSequence"), "ImagePositionPatient", None)
                 for frame in frames]
    if any(position is not None for position in positions):
        if any(position is None for position in positions):
            raise ValueError("DICOM frame positions must be present for every frame")
    else:
        dz = float(fallback)
        if not np.isfinite(dz) or dz <= 0:
            raise ValueError("DICOM slice spacing must be positive and finite")
        origin = np.asarray(getattr(ds, "ImagePositionPatient", (0., 0., 0.)), dtype=float)
        positions = origin + np.arange(len(arr))[:, None] * dz * direction[:, 2]
    order, dz, origin = _regular_grid(positions, direction, fallback)
    return Volume(arr[order], (dz, *pixel_spacing), origin, tuple(direction.ravel()))
