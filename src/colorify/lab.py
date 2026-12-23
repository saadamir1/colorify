from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    import cv2

    image = np.clip(rgb, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    import cv2

    packed = lab.astype(np.float32).copy()
    packed[:, :, 0] = np.clip(packed[:, :, 0], 0, 100) * 255.0 / 100.0
    packed[:, :, 1] = np.clip(packed[:, :, 1] + 128.0, 0, 255)
    packed[:, :, 2] = np.clip(packed[:, :, 2] + 128.0, 0, 255)
    rgb = cv2.cvtColor(packed.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32)


def load_resized_rgb(path, size: int = 128) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(image, dtype=np.float32)
