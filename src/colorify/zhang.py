from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "zhang"

ASSETS = {
    "colorization_deploy_v2.prototxt": (
        "https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt"
    ),
    "pts_in_hull.npy": (
        "https://github.com/richzhang/colorization/raw/caffe/colorization/resources/pts_in_hull.npy"
    ),
    "colorization_release_v2.caffemodel": (
        "https://github.com/spmallick/learnopencv/releases/download/Colorization/colorization_release_v2.caffemodel"
    ),
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "colorify-eval/2.1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        dest.write_bytes(response.read())


def ensure_zhang() -> dict[str, Path]:
    paths = {}
    for name, url in ASSETS.items():
        dest = MODEL_DIR / name
        min_bytes = 1_000_000 if name.endswith(".caffemodel") else 100
        if not dest.exists() or dest.stat().st_size < min_bytes:
            _download(url, dest)
        paths[name] = dest
    return paths


_NET = None
_PTS = None


def _zhang_net():
    global _NET, _PTS
    import cv2

    if _NET is None:
        files = ensure_zhang()
        proto = str(files["colorization_deploy_v2.prototxt"])
        weights = str(files["colorization_release_v2.caffemodel"])
        if hasattr(cv2.dnn, "readNetFromCaffe"):
            _NET = cv2.dnn.readNetFromCaffe(proto, weights)
        else:
            _NET = cv2.dnn.readNet(weights, proto)
        pts = np.load(str(files["pts_in_hull.npy"]))
        _PTS = pts.transpose().reshape(2, 313, 1, 1)
        _NET.getLayer(_NET.getLayerId("class8_ab")).blobs = [_PTS.astype(np.float32)]
        _NET.getLayer(_NET.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, dtype=np.float32)]
    return _NET


def colorize_zhang(path) -> np.ndarray:
    import cv2

    net = _zhang_net()
    bgr = cv2.imread(str(path))
    if bgr is None:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    scaled = bgr.astype(np.float32) / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    resized = cv2.resize(lightness, (224, 224))
    net.setInput(cv2.dnn.blobFromImage(resized - 50))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (bgr.shape[1], bgr.shape[0]))
    out_lab = np.concatenate((lightness[:, :, None], ab), axis=2)
    out_bgr = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR), 0, 1)
    out_rgb = cv2.cvtColor((out_bgr * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    return out_rgb.astype(np.float32)
