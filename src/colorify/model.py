from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from colorify.lab import lab_to_rgb, load_resized_rgb, rgb_to_lab

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = ROOT / "models" / "lab_unet.pt"
N_BINS = 16
AB_MIN = -96.0
AB_MAX = 96.0
DECODE_TEMP = 0.18
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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

    def encode_lightness(self, lightness_01: torch.Tensor) -> torch.Tensor:
        return lightness_01 * 2.0 - 1.0

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    """ImageNet ResNet-18 encoder + U-Net decoder, Lab ab-bin head."""

    def __init__(self, n_classes: int = N_BINS * N_BINS, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def encoder_modules(self):
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]

    def encoder_parameters(self):
        for module in self.encoder_modules():
            yield from module.parameters()

    def decoder_parameters(self):
        encoder_ids = {id(param) for param in self.encoder_parameters()}
        for param in self.parameters():
            if id(param) not in encoder_ids:
                yield param

    def encode_lightness(self, lightness_01: torch.Tensor) -> torch.Tensor:
        rgb = lightness_01.repeat(1, 3, 1, 1)
        mean = rgb.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = rgb.new_tensor(IMAGENET_STD)[None, :, None, None]
        return (rgb - mean) / std

    def forward(self, x):
        height, width = x.shape[-2:]
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        d4 = self.up4(x4, x3)
        d3 = self.up3(d4, x2)
        d2 = self.up2(d3, x1)
        d1 = self.up1(d2, x0)
        logits = self.head(d1)
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_ab(logits: torch.Tensor, temperature: float | None = None) -> torch.Tensor:
    temp = DECODE_TEMP if temperature is None else temperature
    centers = torch.from_numpy(ab_centers()).to(logits.device)
    probs = torch.softmax(logits / temp, dim=1)
    a = torch.sum(probs * centers[:, 0][None, :, None, None], dim=1)
    b = torch.sum(probs * centers[:, 1][None, :, None, None], dim=1)
    return torch.stack([a, b], dim=1)


def build_model(arch: str = "resnet18_unet", pretrained: bool = True) -> nn.Module:
    if arch == "lab_unet":
        return LabUNet()
    return ResNetUNet(pretrained=pretrained)


def load_unet(weights: Path | None = None, map_location=None) -> nn.Module:
    path = weights or WEIGHTS_PATH
    loc = map_location or device()
    blob = torch.load(path, map_location=loc)
    if isinstance(blob, dict) and "state_dict" in blob:
        model = build_model(blob.get("arch", "resnet18_unet"), pretrained=False)
        model.load_state_dict(blob["state_dict"])
    else:
        model = LabUNet()
        model.load_state_dict(blob)
    model.to(loc)
    model.eval()
    return model


def colorize_unet(
    path,
    model: nn.Module | None = None,
    size: int | None = None,
    temperature: float | None = None,
) -> np.ndarray:
    net = model or load_unet()
    original = Image.open(path).convert("RGB")
    if size is not None:
        rgb = load_resized_rgb(path, size=size)
    else:
        rgb = np.asarray(original, dtype=np.float32)
    height, width = rgb.shape[:2]
    pad_h = (32 - height % 32) % 32
    pad_w = (32 - width % 32) % 32
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    lab = rgb_to_lab(rgb)
    lightness_01 = torch.from_numpy(lab[:, :, 0] / 100.0)[None, None, :, :].float()
    encoded = net.encode_lightness(lightness_01).to(next(net.parameters()).device)
    with torch.no_grad():
        ab = decode_ab(net(encoded), temperature=temperature).cpu().squeeze(0).numpy()
    out_lab = np.zeros_like(lab)
    out_lab[:, :, 0] = lab[:, :, 0]
    out_lab[:, :, 1] = ab[0]
    out_lab[:, :, 2] = ab[1]
    color = lab_to_rgb(out_lab)[:height, :width]
    if size is not None:
        restored = Image.fromarray(color.astype(np.uint8), mode="RGB").resize(original.size, Image.BICUBIC)
        return np.asarray(restored, dtype=np.float32)
    return color.astype(np.float32)
