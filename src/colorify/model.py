from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from colorify.lab import lab_to_rgb, load_resized_rgb, rgb_to_lab

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = ROOT / "models" / "lab_unet.pt"
N_BINS = 16
AB_MIN = -96.0
AB_MAX = 96.0
DECODE_TEMP = 0.18


def ab_centers() -> np.ndarray:
    axis = np.linspace(AB_MIN, AB_MAX, N_BINS, dtype=np.float32)
    aa, bb = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([aa.reshape(-1), bb.reshape(-1)], axis=1)


def ab_to_class(ab: np.ndarray) -> np.ndarray:
    axis = np.linspace(AB_MIN, AB_MAX, N_BINS, dtype=np.float32)
    a_idx = np.abs(ab[0][..., None] - axis).argmin(axis=-1)
    b_idx = np.abs(ab[1][..., None] - axis).argmin(axis=-1)
    return (a_idx * N_BINS + b_idx).astype(np.int64)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LabUNet(nn.Module):
    """Last-year U-Net, now classifying Lab ab bins from L."""

    def __init__(self, n_classes: int = N_BINS * N_BINS):
        super().__init__()
        self.enc1 = ConvBlock(1, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_ab(logits: torch.Tensor, temperature: float = DECODE_TEMP) -> torch.Tensor:
    centers = torch.from_numpy(ab_centers()).to(logits.device)
    probs = torch.softmax(logits / temperature, dim=1)
    a = torch.sum(probs * centers[:, 0][None, :, None, None], dim=1)
    b = torch.sum(probs * centers[:, 1][None, :, None, None], dim=1)
    return torch.stack([a, b], dim=1)


def load_unet(weights: Path | None = None, map_location=None) -> LabUNet:
    path = weights or WEIGHTS_PATH
    model = LabUNet()
    state = torch.load(path, map_location=map_location or device())
    model.load_state_dict(state)
    model.to(map_location or device())
    model.eval()
    return model


def colorize_unet(path, model: LabUNet | None = None, size: int | None = None) -> np.ndarray:
    net = model or load_unet()
    original = Image.open(path).convert("RGB")
    if size is not None:
        rgb = load_resized_rgb(path, size=size)
    else:
        rgb = np.asarray(original, dtype=np.float32)
    height, width = rgb.shape[:2]
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    lab = rgb_to_lab(rgb)
    lightness = torch.from_numpy(lab[:, :, 0] / 50.0 - 1.0)[None, None, :, :].float()
    lightness = lightness.to(next(net.parameters()).device)
    with torch.no_grad():
        ab = decode_ab(net(lightness)).cpu().squeeze(0).numpy()
    out_lab = np.zeros_like(lab)
    out_lab[:, :, 0] = lab[:, :, 0]
    out_lab[:, :, 1] = ab[0]
    out_lab[:, :, 2] = ab[1]
    color = lab_to_rgb(out_lab)[:height, :width]
    if size is not None:
        restored = Image.fromarray(color.astype(np.uint8), mode="RGB").resize(original.size, Image.BICUBIC)
        return np.asarray(restored, dtype=np.float32)
    return color.astype(np.float32)
