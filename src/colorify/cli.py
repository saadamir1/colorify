from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from colorify.data import coco_image_dir, list_images
from colorify.images import colorize_gray_copy, ensure_public
from colorify.metrics import load_rgb, score_pair
from colorify.model import WEIGHTS_PATH, colorize_unet, load_unet
from colorify.train import train_unet
from colorify.zhang import colorize_zhang

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "eval" / "report.json"
OUT_DIR = ROOT / "outputs"


def _mean(rows: list[dict], key: str) -> float:
    return round(float(np.mean([row[key] for row in rows])), 4) if rows else 0.0


def _score_method(name: str, paths: list[Path], predict) -> dict:
    rows = []
    for path in paths:
        target = load_rgb(path)
        pred = predict(path)
        if pred.shape[:2] != target.shape[:2]:
            pred_img = Image.fromarray(pred.astype(np.uint8), mode="RGB").resize(
                (target.shape[1], target.shape[0]), Image.BICUBIC
            )
            pred = np.asarray(pred_img, dtype=np.float32)
        scores = score_pair(pred, target)
        rows.append({"image": path.name, **scores})
    return {
        "method": name,
        "n": len(rows),
        "mean_psnr": _mean(rows, "psnr"),
        "mean_ssim": _mean(rows, "ssim"),
        "images": rows,
    }


def evaluate(use_coco: bool = True, coco_n: int = 200, use_zhang: bool = True, train_n: int = 1600) -> dict:
    public = ensure_public()
    methods = {
        "gray_copy": _score_method("gray-copy: copy L into R, G, and B", public, colorize_gray_copy),
    }
    if WEIGHTS_PATH.exists():
        model = load_unet()
        methods["lab_unet"] = _score_method(
            "ResNet-18 Lab U-Net trained on COCO", public, lambda path: colorize_unet(path, model)
        )
    if use_zhang:
        try:
            methods["zhang_dnn"] = _score_method("Zhang 2016 colorizer via OpenCV DNN", public, colorize_zhang)
        except Exception as exc:
            methods["zhang_dnn"] = {"method": "Zhang 2016 colorizer via OpenCV DNN", "error": str(exc)}
    coco_block = None
    if use_coco:
        try:
            all_coco = list_images(coco_image_dir())
            holdout = all_coco[train_n:] if len(all_coco) > train_n else all_coco[-min(coco_n, len(all_coco)) :]
            coco_paths = holdout[:coco_n]
            coco_methods = {
                "gray_copy": _score_method("gray-copy", coco_paths, colorize_gray_copy),
            }
            if WEIGHTS_PATH.exists():
                model = load_unet()
                coco_methods["lab_unet"] = _score_method(
                    "ResNet-18 Lab U-Net", coco_paths, lambda path: colorize_unet(path, model)
                )
            if use_zhang and "error" not in methods.get("zhang_dnn", {}):
                coco_methods["zhang_dnn"] = _score_method("Zhang DNN", coco_paths, colorize_zhang)
            coco_block = {"n": len(coco_paths), "methods": coco_methods}
        except Exception as exc:
            coco_block = {"error": str(exc)}
    report = {
        "public_photos": methods,
        "coco_holdout": coco_block,
        "note": (
            "PSNR uses data_range 255. Gray-copy can win PSNR because it keeps luminance exact. "
            "SSIM and visible color are the better check for a colorizer. "
            "Notebook PSNR 8.31 used a [0,1] formula on tensors that were normalized to [-1,1]."
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def colorize_file(src: Path, dest: Path, method: str = "zhang") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if method == "gray":
        pred = colorize_gray_copy(src)
    elif method == "zhang":
        pred = colorize_zhang(src)
    else:
        pred = colorize_unet(src)
    Image.fromarray(pred.astype(np.uint8), mode="RGB").save(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="colorify", description="Colorify train, metrics, and colorize")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed", help="Download public color photos and write grayscale copies")
    ev = sub.add_parser("eval", help="Score gray-copy, Lab U-Net, and optional Zhang DNN")
    ev.add_argument("--no-coco", action="store_true")
    ev.add_argument("--no-zhang", action="store_true")
    ev.add_argument("--coco-n", type=int, default=200)
    run = sub.add_parser("colorize", help="Colorize one grayscale or color image")
    run.add_argument("image")
    run.add_argument("--method", choices=["unet", "zhang", "gray"], default="zhang")
    run.add_argument("--out", default=None)
    pair = sub.add_parser("score", help="Score a prediction against a color reference")
    pair.add_argument("pred")
    pair.add_argument("target")
    tr = sub.add_parser("train", help="Train the Lab ResNet U-Net on a COCO subset")
    tr.add_argument("--epochs", type=int, default=16)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--train-n", type=int, default=8000)
    tr.add_argument("--size", type=int, default=160)
    args = parser.parse_args(argv)

    if args.cmd == "seed":
        paths = ensure_public()
        print(json.dumps({"wrote": [str(path) for path in paths]}, indent=2))
        return 0
    if args.cmd == "eval":
        print(json.dumps(evaluate(use_coco=not args.no_coco, coco_n=args.coco_n, use_zhang=not args.no_zhang), indent=2))
        return 0
    if args.cmd == "colorize":
        src = Path(args.image)
        dest = Path(args.out) if args.out else OUT_DIR / f"{src.stem}-{args.method}.jpg"
        print(json.dumps({"wrote": str(colorize_file(src, dest, method=args.method))}, indent=2))
        return 0
    if args.cmd == "score":
        print(json.dumps(score_pair(load_rgb(args.pred), load_rgb(args.target)), indent=2))
        return 0
    if args.cmd == "train":
        print(
            json.dumps(
                train_unet(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    train_n=args.train_n,
                    size=args.size,
                ),
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
