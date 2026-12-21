"""Configuration and serialization for native segmentation training."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import asdict, dataclass, field
from numbers import Integral
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class TrainerConfig:
    """Training configuration (stored in every checkpoint)."""

    network: str = "residual_unet"
    network_kwargs: Dict[str, Any] = field(default_factory=dict)
    in_ch: int = 1
    n_classes: int = 5
    deep_supervision: bool = True
    epochs: int = 1000
    iterations_per_epoch: int = 250
    val_iterations: int = 50
    batch_size: int = 2
    patch_size: Tuple[int, int, int] = (128, 128, 128)
    lr: float = 1e-2
    momentum: float = 0.99
    nesterov: bool = True
    weight_decay: float = 3e-5
    poly_exponent: float = 0.9
    grad_clip: float = 12.0
    amp: bool = True
    weight_dice: float = 1.0
    weight_ce: float = 1.0
    batch_dice: bool = False
    val_every: int = 1
    ema_alpha: float = 0.9
    foreground_oversample: float = 0.33
    augment: bool = True
    num_workers: int = 0
    seed: int = 0
    deterministic: bool = True
    device: str = "auto"
    out_dir: str = "runs/segmentation"
    resume: bool = False
    save_every: int = 1
    verbose: bool = True

    def __post_init__(self) -> None:
        for name in ("epochs", "iterations_per_epoch", "val_iterations", "batch_size", "val_every", "save_every"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        for name, minimum in (("in_ch", 1), ("n_classes", 2), ("num_workers", 0), ("seed", 0)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer at least {minimum}")
            setattr(self, name, int(value))
        patch = tuple(self.patch_size)
        if len(patch) != 3 or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Integral) or p < 1
                                  for p in patch):
            raise ValueError("patch_size must contain three positive integers")
        self.patch_size = tuple(map(int, patch))
        for name in ("lr", "momentum", "weight_decay", "poly_exponent", "grad_clip",
                     "weight_dice", "weight_ce", "ema_alpha", "foreground_oversample"):
            value = getattr(self, name)
            try:
                valid = not isinstance(value, (bool, np.bool_)) and math.isfinite(value) and value >= 0
            except TypeError:
                valid = False
            if (not valid or (name in ("lr", "poly_exponent", "grad_clip") and value == 0)
                    or (name in ("ema_alpha", "foreground_oversample") and value > 1)):
                raise ValueError(f"invalid {name} in trainer configuration")
            setattr(self, name, float(value))
        if self.nesterov and self.momentum == 0:
            raise ValueError("nesterov requires positive momentum")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainerConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        if "patch_size" in kw:
            kw["patch_size"] = tuple(kw["patch_size"])
        return cls(**kw)
