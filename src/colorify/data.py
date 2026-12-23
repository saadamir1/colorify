from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
COCO_DIR = Path(r"D:\temp\coco\val2017")
HF_COCO = "vikhyatk/coco-val"


def coco_image_dir() -> Path:
    if COCO_DIR.exists() and any(COCO_DIR.glob("*.jpg")):
        return COCO_DIR
    local = RAW_DIR / "coco_val"
    if local.exists() and any(local.glob("*.jpg")):
        return local
    return download_coco_subset(local)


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


def list_images(folder: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    if limit is not None:
        return paths[:limit]
    return paths
