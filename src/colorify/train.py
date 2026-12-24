from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from colorify.data import coco_train_dir, download_coco_train_subset, list_images
from colorify.lab import load_resized_rgb, rgb_to_lab
from colorify.model import N_BINS, WEIGHTS_PATH, ResNetUNet, ab_to_class, device

ROOT = Path(__file__).resolve().parents[2]


class ColorDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 160, augment: bool = True):
        self.paths = paths
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        rgb = load_resized_rgb(self.paths[idx], size=self.size)
        if self.augment and np.random.rand() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        lab = rgb_to_lab(rgb)
        lightness_01 = torch.from_numpy(lab[:, :, 0] / 100.0)[None, :, :].float()
        ab = np.stack([lab[:, :, 1], lab[:, :, 2]], axis=0)
        labels = torch.from_numpy(ab_to_class(ab))
        return lightness_01, labels


def class_weights(paths: list[Path], size: int = 160) -> torch.Tensor:
    counts = np.ones(N_BINS * N_BINS, dtype=np.float64)
    sample = paths if len(paths) <= 2000 else paths[:: max(1, len(paths) // 2000)]
    for path in sample:
        rgb = load_resized_rgb(path, size=size)
        lab = rgb_to_lab(rgb)
        labels = ab_to_class(np.stack([lab[:, :, 1], lab[:, :, 2]], axis=0))
        counts += np.bincount(labels.ravel(), minlength=N_BINS * N_BINS)
    # Zhang-style: rare colors get more weight, clipped so gray is not ignored.
    weights = np.sqrt(counts.mean() / counts)
    weights = np.clip(weights, 0.15, 10.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _set_encoder_trainable(net: ResNetUNet, trainable: bool) -> None:
    for param in net.encoder_parameters():
        param.requires_grad = trainable


def train_unet(
    epochs: int = 16,
    batch_size: int = 8,
    lr: float = 2e-4,
    train_n: int = 8000,
    size: int = 160,
    freeze_epochs: int = 2,
    out_path: Path | None = None,
) -> dict:
    folder = coco_train_dir()
    paths = list_images(folder)
    if len(paths) < train_n:
        folder = download_coco_train_subset(folder, limit=train_n)
        paths = list_images(folder)
    if len(paths) < 50:
        raise RuntimeError(f"Need COCO train images in {folder}")
    train_paths = paths[: min(train_n, len(paths))]
    loader = DataLoader(
        ColorDataset(train_paths, size=size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    net = ResNetUNet(pretrained=True).to(device())
    _set_encoder_trainable(net, False)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=lr)
    weights = class_weights(train_paths, size=size).to(device())
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=device().type == "cuda")
    history = []
    net.train()
    for epoch in range(1, epochs + 1):
        if epoch == freeze_epochs + 1:
            _set_encoder_trainable(net, True)
            opt = torch.optim.Adam(
                [
                    {"params": list(net.encoder_parameters()), "lr": lr * 0.25},
                    {"params": list(net.decoder_parameters()), "lr": lr},
                ]
            )
        losses = []
        for lightness_01, labels in loader:
            lightness_01 = lightness_01.to(device())
            labels = labels.to(device())
            encoded = net.encode_lightness(lightness_01)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device().type == "cuda"):
                logits = net(encoded)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        history.append({"epoch": epoch, "ce": round(mean_loss, 4), "encoder_frozen": epoch <= freeze_epochs})
        print(f"epoch {epoch}/{epochs} ce {mean_loss:.4f}", flush=True)
        ckpt = ROOT / "outputs" / "ckpt" / f"epoch_{epoch}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": "resnet18_unet", "state_dict": net.state_dict(), "epoch": epoch}, ckpt)
    dest = out_path or WEIGHTS_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "resnet18_unet", "state_dict": net.state_dict()}, dest)
    report = {
        "weights": str(dest),
        "device": str(device()),
        "arch": "resnet18_unet",
        "n_train": len(train_paths),
        "epochs": epochs,
        "size": size,
        "freeze_epochs": freeze_epochs,
        "history": history,
        "source": "Filtered COCO 2017 train subset, ImageNet ResNet-18 U-Net classifying ab bins from L",
        "decode": "annealed mean over 16x16 ab bins",
        "class_weights": "sqrt inverse frequency so rare colors are not ignored",
        "pretrained_encoder": "ImageNet ResNet-18, frozen for the first epochs then unfrozen",
    }
    (ROOT / "eval" / "train_unet.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
