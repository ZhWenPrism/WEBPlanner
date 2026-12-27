"""Lazy PyTorch backend for fitting and predicting scalar sac image scores."""
from __future__ import annotations
from typing import Any, Dict
import numpy as np

def build_cnn(in_ch: int = 2, width: int = 8):
    import torch.nn as nn

    def block(ci: int, co: int, stride: int):
        return [nn.Conv3d(ci, co, 3, stride=stride, padding=1), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01)]

    w = width
    return nn.Sequential(*block(in_ch, w, 1), *block(w, 2 * w, 2), *block(2 * w, 4 * w, 2), *block(4 * w, 4 * w, 2),
                         nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * w, 1))


def fit_cnn(F: np.ndarray, y: np.ndarray, *, target, width, epochs,
            batch_size, lr, seed, device, build_network) -> Dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device
    net = build_network(F.shape[1], width).to(dev)
    if target == "width_step":
        mu, sd = float(y.mean()), float(y.std()) or 1.0
        loss_fn = torch.nn.MSELoss()
    else:
        mu, sd = 0.0, 1.0
        loss_fn = torch.nn.BCEWithLogitsLoss()
    t = (y - mu) / sd
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    n, history = len(F), []
    for _ in range(epochs):
        net.train()
        perm, total = rng.permutation(n), 0.0
        for s in range(0, n, batch_size):
            b = perm[s:s + batch_size]
            xb = F[b].copy()
            for ax in (2, 3, 4):                                   # random mirroring per batch
                if rng.random() < 0.5:
                    xb = np.flip(xb, axis=ax)
            xb = torch.from_numpy(np.ascontiguousarray(xb, np.float32)).to(dev)
            tb = torch.from_numpy(t[b].astype(np.float32)).to(dev)
            opt.zero_grad()
            loss = loss_fn(net(xb)[:, 0], tb)
            if not torch.isfinite(loss):
                raise ValueError("image scorer training loss must be finite")
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in net.parameters()):
                raise ValueError("image scorer training gradients must be finite")
            opt.step()
            total += float(loss.item()) * len(b)
        history.append(total / n)
    return {"net": net, "mu": mu, "sd": sd, "history": history}


def predict_cnn(state, F: np.ndarray, *, batch_size, device) -> np.ndarray:
    import torch

    net, dev = state["net"], device
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(F), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(F[s:s + batch_size], np.float32)).to(dev)
            prediction = net(xb)
            if (not isinstance(prediction, torch.Tensor) or prediction.ndim != 2
                    or prediction.shape != (len(xb), 1) or prediction.is_complex()
                    or not torch.isfinite(prediction).all()):
                raise ValueError("CNN image scores must be finite real scalars aligned with batch rows")
            if prediction.dtype in (torch.float16, torch.bfloat16):
                prediction = prediction.float()
            out.append(prediction[:, 0].cpu().numpy())
    return np.concatenate(out).astype(float) * state["sd"] + state["mu"]

