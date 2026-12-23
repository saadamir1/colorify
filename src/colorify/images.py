from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DIR = ROOT / "data" / "public"
COLOR_DIR = PUBLIC_DIR / "color"
GRAY_DIR = PUBLIC_DIR / "gray"

# Wikimedia Commons thumbs. Credit in SOURCES.md.
PUBLIC_IMAGES = [
    (
        "fronalpstock.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/Fronalpstock_big.jpg/500px-Fronalpstock_big.jpg",
    ),
    (
        "eiffel.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a8/Tour_Eiffel_Wikimedia_Commons.jpg/500px-Tour_Eiffel_Wikimedia_Commons.jpg",
    ),
    (
        "sunflower.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Sunflower_from_Silesia2.jpg/500px-Sunflower_from_Silesia2.jpg",
    ),
    (
        "oranges.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Ambersweet_oranges.jpg/500px-Ambersweet_oranges.jpg",
    ),
]


def ensure_public() -> list[Path]:
    COLOR_DIR.mkdir(parents=True, exist_ok=True)
    GRAY_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in PUBLIC_IMAGES:
        dest = COLOR_DIR / name
        if not dest.exists() or dest.stat().st_size < 1000:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; colorify-eval/2.0; educational)"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                dest.write_bytes(response.read())
        gray = GRAY_DIR / name
        Image.open(dest).convert("L").save(gray)
        paths.append(dest)
    return paths


def gray_to_rgb(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    stacked = np.stack([gray, gray, gray], axis=2)
    return stacked.astype(np.float32)


def colorize_gray_copy(color_path: Path) -> np.ndarray:
    gray = np.asarray(Image.open(color_path).convert("L"), dtype=np.float32)
    return gray_to_rgb(gray)
