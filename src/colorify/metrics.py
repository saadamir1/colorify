from __future__ import annotations

import numpy as np
from PIL import Image


def load_rgb(path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32)


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    mse = float(np.mean((pred.astype(np.float32) - target.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range ** 2) / mse))


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    x = pred.astype(np.float32)
    y = target.astype(np.float32)
    if x.ndim == 3:
        return float(np.mean([ssim(x[:, :, c], y[:, :, c], data_range) for c in range(x.shape[2])]))
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = float(x.mean())
    mu_y = float(y.mean())
    sigma_x = float(x.var())
    sigma_y = float(y.var())
    sigma_xy = float(((x - mu_x) * (y - mu_y)).mean())
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return float(num / den) if den else 0.0


def score_pair(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    return {"psnr": round(psnr(pred, target), 4), "ssim": round(ssim(pred, target), 4)}
