"""Local Flask demo: colorize a grayscale or color photo."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from flask import Flask, redirect, render_template, request
from PIL import Image

from colorify.images import GRAY_DIR, ensure_public
from colorify.model import WEIGHTS_PATH, colorize_unet, load_unet
from colorify.zhang import MODEL_DIR, colorize_zhang

app = Flask(__name__)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
SAMPLES = ("eiffel.jpg", "sunflower.jpg", "oranges.jpg", "fronalpstock.jpg")

_UNET = None


def unet():
    global _UNET
    if _UNET is None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(f"Missing trained weights: {WEIGHTS_PATH}")
        _UNET = load_unet()
    return _UNET


def image_to_base64(image: Image.Image) -> str:
    buffered = BytesIO()
    image.convert("RGB").save(buffered, format="JPEG", quality=90)
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def to_gray_rgb(image: Image.Image) -> Image.Image:
    return Image.merge("RGB", [image.convert("L")] * 3)


def allowed(name: str) -> bool:
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def zhang_ready() -> bool:
    weights = MODEL_DIR / "colorization_release_v2.caffemodel"
    return weights.exists() and weights.stat().st_size > 1_000_000


def colorize_image(image: Image.Image, method: str) -> Image.Image:
    tmp = Path(app.root_path) / "outputs" / "_demo_input.jpg"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    gray = to_gray_rgb(image)
    gray.save(tmp, quality=95)
    if method == "zhang":
        pred = colorize_zhang(tmp)
    else:
        pred = colorize_unet(tmp, unet())
    return Image.fromarray(pred.astype("uint8"), mode="RGB")


@app.route("/")
def home():
    ensure_public()
    return render_template(
        "index.html",
        samples=SAMPLES,
        zhang_ready=zhang_ready(),
        weights_ready=WEIGHTS_PATH.exists(),
    )


@app.route("/sample/<name>")
def sample(name: str):
    if name not in SAMPLES:
        return redirect("/")
    ensure_public()
    path = GRAY_DIR / name
    method = request.args.get("method", "unet")
    if method == "zhang" and not zhang_ready():
        method = "unet"
    original = Image.open(path)
    colorized = colorize_image(original, method)
    return render_template(
        "result.html",
        original_img=image_to_base64(to_gray_rgb(original)),
        generated_img=image_to_base64(colorized),
        method=method,
        source=name,
    )


@app.route("/upload", methods=["POST"])
def upload_image():
    if "file" not in request.files or not request.files["file"].filename:
        return redirect("/")
    uploaded = request.files["file"]
    if not allowed(uploaded.filename):
        return redirect("/")
    method = request.form.get("method", "unet")
    if method == "zhang" and not zhang_ready():
        method = "unet"
    original = Image.open(uploaded.stream).convert("RGB")
    colorized = colorize_image(original, method)
    return render_template(
        "result.html",
        original_img=image_to_base64(to_gray_rgb(original)),
        generated_img=image_to_base64(colorized),
        method=method,
        source=uploaded.filename,
    )


if __name__ == "__main__":
    app.run(debug=False, port=5001, use_reloader=False)
