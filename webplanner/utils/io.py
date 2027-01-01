"""Reading and writing volumes (NIfTI through SimpleITK or nibabel, NumPy archives as a fallback) and JSON records."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Union

import numpy as np

from ..types import Volume
from .atomic import staged_path
from .json_io import (read_json, write_json, _Encoder, _unique_object,
                      _finite_json_float, _invalid_json_constant)

PathLike = Union[str, Path]


def load_volume(path: PathLike) -> Volume:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                raise ValueError("volume archives cannot repeat array names")
            return Volume(z["array"], tuple(z["spacing"]), tuple(z.get("origin", (0.0, 0.0, 0.0))),
                          tuple(z.get("direction", np.eye(3).ravel())))
    try:
        import SimpleITK as sitk

        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img)                       # (z, y, x)
        sx, sy, sz = img.GetSpacing()
        ox, oy, oz = img.GetOrigin()
        return Volume(arr, (sz, sy, sx), (oz, oy, ox), tuple(img.GetDirection()))
    except ImportError:
        import nibabel as nib

        img = nib.load(str(path))
        arr = np.asarray(img.dataobj).transpose(2, 1, 0)        # nibabel is (x, y, z)
        lps_affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ img.affine
        spacing_xyz = np.linalg.norm(lps_affine[:3, :3], axis=0)
        direction = lps_affine[:3, :3] / spacing_xyz
        return Volume(arr, tuple(spacing_xyz[::-1]), tuple(lps_affine[:3, 3][::-1]),
                      tuple(direction.ravel()))


def save_volume(vol: Volume, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        with staged_path(path) as temporary:
            np.savez_compressed(temporary, array=vol.array, spacing=np.asarray(vol.spacing),
                                origin=np.asarray(vol.origin), direction=np.asarray(vol.direction))
        return path
    atomic = path.name.lower().endswith((".nii", ".nii.gz"))
    with (staged_path(path) if atomic else nullcontext(path)) as destination:
        try:
            import SimpleITK as sitk

            img = sitk.GetImageFromArray(vol.array)
            img.SetSpacing(tuple(reversed(vol.spacing)))
            img.SetOrigin(tuple(reversed(vol.origin)))
            img.SetDirection(tuple(vol.direction))
            sitk.WriteImage(img, str(destination), useCompression=True)
        except ImportError:
            import nibabel as nib

            lps_affine = np.eye(4)
            lps_affine[:3, :3] = np.asarray(vol.direction).reshape(3, 3) @ np.diag(list(reversed(vol.spacing)))
            lps_affine[:3, 3] = tuple(reversed(vol.origin))
            aff = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps_affine
            nib.save(nib.Nifti1Image(vol.array.transpose(2, 1, 0), aff), str(destination))
    return path
