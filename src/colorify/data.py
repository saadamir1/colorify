from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
HF_COCO = "vikhyatk/coco-val"
HF_COCO_TRAIN = "ayushshah/coco-2017-image-colorization-224"


def _has_images(folder: Path) -> bool:
    return folder.exists() and any(folder.glob("*.jpg"))


def coco_image_dir() -> Path:
    local = RAW_DIR / "coco_val"
    if _has_images(local):
        return local
    return download_coco_subset(local)


def coco_train_dir() -> Path:
    local = RAW_DIR / "coco_train"
    if _has_images(local):
        return local
    return download_coco_train_subset(local)


def download_coco_subset(dest: Path, limit: int = 2000) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.jpg"))
    if len(existing) >= min(limit, 500):
        return dest
    from datasets import load_dataset

    dataset = load_dataset(HF_COCO, split="validation")
    count = 0
    for idx, row in enumerate(dataset):
        if count >= limit:
            break
        image = row["image"]
        if not isinstance(image, Image.Image):
            continue
        image.convert("RGB").save(dest / f"{idx:05d}.jpg", quality=90)
        count += 1
    return dest


def _is_low_color(image: Image.Image, min_std: float = 8.0) -> bool:
    rgb = image.convert("RGB")
    extrema = rgb.getextrema()
    if all(lo == hi for lo, hi in extrema):
        return True
    arr = np.asarray(rgb, dtype=np.float32)
    return float(arr.std()) < min_std


def download_coco_train_subset(dest: Path, limit: int = 8000) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.jpg"))
    if len(existing) >= limit:
        return dest
    from datasets import load_dataset

    dataset = load_dataset(HF_COCO_TRAIN, split="train", streaming=True)
    count = len(existing)
    for idx, row in enumerate(dataset):
        if count >= limit:
            break
        dest_path = dest / f"{idx:05d}.jpg"
        if dest_path.exists():
            count += 1
            continue
        image = row["image"]
        if not isinstance(image, Image.Image):
            continue
        rgb = image.convert("RGB")
        if _is_low_color(rgb):
            continue
        rgb.save(dest_path, quality=90)
        count += 1
        if count % 500 == 0:
            print(f"saved {count}/{limit} train images", flush=True)
    return dest


def list_images(folder: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    if limit is not None:
        return paths[:limit]
    return paths
