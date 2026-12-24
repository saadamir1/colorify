import numpy as np

from colorify.images import gray_to_rgb
from colorify.metrics import psnr, ssim


def test_psnr_identical_is_high():
    image = np.full((16, 16, 3), 120, dtype=np.float32)
    assert psnr(image, image) >= 90


def test_ssim_identical_is_one():
    image = np.arange(16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    assert ssim(image, image) > 0.99


def test_gray_copy_keeps_shape():
    gray = np.arange(12, dtype=np.float32).reshape(3, 4)
    rgb = gray_to_rgb(gray)
    assert rgb.shape == (3, 4, 3)
    assert np.allclose(rgb[:, :, 0], rgb[:, :, 2])


def test_lab_roundtrip_keeps_shape():
    from colorify.lab import lab_to_rgb, rgb_to_lab

    rgb = np.zeros((16, 16, 3), dtype=np.float32)
    rgb[:, :, 0] = 180
    rgb[:, :, 1] = 40
    rgb[:, :, 2] = 40
    restored = lab_to_rgb(rgb_to_lab(rgb))
    assert restored.shape == rgb.shape


def test_resnet_unet_forward_shape():
    import torch

    from colorify.model import ResNetUNet

    net = ResNetUNet(pretrained=False)
    lightness = torch.rand(1, 1, 64, 64)
    logits = net(net.encode_lightness(lightness))
    assert logits.shape == (1, 256, 64, 64)


def test_demo_temp_clamps():
    from app import parse_temp

    assert parse_temp("0.18") == 0.18
    assert parse_temp("0.01") == 0.08
    assert parse_temp("9") == 0.50
    assert parse_temp("bad") == 0.18


def test_home_page_loads():
    from app import app

    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Colorify" in response.data
    assert b"temperature" in response.data


def test_decode_temp_default_is_runtime():
    import torch

    from colorify.model import DECODE_TEMP, decode_ab

    logits = torch.zeros(1, 256, 4, 4)
    out = decode_ab(logits)
    assert out.shape == (1, 2, 4, 4)
    assert DECODE_TEMP > 0
