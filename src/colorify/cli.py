from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from colorify.images import colorize_gray_copy, ensure_public
from colorify.metrics import load_rgb, score_pair

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "eval" / "report.json"
OUT_DIR = ROOT / "outputs"


def eval_gray_baseline() -> dict:
    paths = ensure_public()
    rows = []
    for path in paths:
        target = load_rgb(path)
        pred = colorize_gray_copy(path)
        scores = score_pair(pred, target)
        rows.append({"image": path.name, **scores})
    report = {
        "method": "gray-copy baseline: copy L into R, G, and B",
        "n": len(rows),
        "mean_psnr": round(float(np.mean([row["psnr"] for row in rows])), 4) if rows else 0.0,
        "mean_ssim": round(float(np.mean([row["ssim"] for row in rows])), 4) if rows else 0.0,
        "images": rows,
        "note": "This is a measured floor on public photos. Notebook U-Net / Pix2Pix scores stay separate.",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def colorize_file(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pred = colorize_gray_copy(src)
    Image.fromarray(pred.astype(np.uint8), mode="RGB").save(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="colorify", description="Colorify metrics and baseline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed", help="Download public color photos and write grayscale copies")
    sub.add_parser("eval", help="Score the gray-copy baseline with PSNR and SSIM")
    run = sub.add_parser("colorize", help="Write a gray-copy RGB image")
    run.add_argument("image")
    run.add_argument("--out", default=None)
    pair = sub.add_parser("score", help="Score a prediction against a color reference")
    pair.add_argument("pred")
    pair.add_argument("target")
    args = parser.parse_args(argv)

    if args.cmd == "seed":
        paths = ensure_public()
        print(json.dumps({"wrote": [str(path) for path in paths]}, indent=2))
        return 0
    if args.cmd == "eval":
        print(json.dumps(eval_gray_baseline(), indent=2))
        return 0
    if args.cmd == "colorize":
        src = Path(args.image)
        dest = Path(args.out) if args.out else OUT_DIR / f"{src.stem}-graycopy.jpg"
        print(json.dumps({"wrote": str(colorize_file(src, dest))}, indent=2))
        return 0
    if args.cmd == "score":
        print(json.dumps(score_pair(load_rgb(args.pred), load_rgb(args.target)), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
