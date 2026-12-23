from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from colorify.data import coco_image_dir, list_images
from colorify.lab import load_resized_rgb, rgb_to_lab
from colorify.model import N_BINS, WEIGHTS_PATH, LabUNet, ab_to_class, device

ROOT = Path(__file__).resolve().parents[2]


class ColorDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 128):
        self.paths = paths
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        rgb = load_resized_rgb(self.paths[idx], size=self.size)
        lab = rgb_to_lab(rgb)
        lightness = torch.from_numpy(lab[:, :, 0] / 50.0 - 1.0)[None, :, :].float()
        ab = np.stack([lab[:, :, 1], lab[:, :, 2]], axis=0)
        labels = torch.from_numpy(ab_to_class(ab))
        return lightness, labels


def class_weights(paths: list[Path], size: int = 128) -> torch.Tensor:
    counts = np.ones(N_BINS * N_BINS, dtype=np.float64)
    for path in paths:
        rgb = load_resized_rgb(path, size=size)
        lab = rgb_to_lab(rgb)
        labels = ab_to_class(np.stack([lab[:, :, 1], lab[:, :, 2]], axis=0))
        counts += np.bincount(labels.ravel(), minlength=N_BINS * N_BINS)
    weights = counts.mean() / counts
    weights = np.clip(weights, 0.15, 10.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_unet(
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 2e-4,
    train_n: int = 1600,
    size: int = 128,
    out_path: Path | None = None,
) -> dict:
    folder = coco_image_dir()
    paths = list_images(folder)
    if len(paths) < 50:
        raise RuntimeError(f"Need COCO images in {folder}")
    train_paths = paths[: min(train_n, max(1, len(paths) - 100))]
    loader = DataLoader(ColorDataset(train_paths, size=size), batch_size=batch_size, shuffle=True, num_workers=0)
    net = LabUNet().to(device())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    weights = class_weights(train_paths, size=size).to(device())
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    history = []
    net.train()
    for epoch in range(1, epochs + 1):
        losses = []
        for lightness, labels in loader:
            lightness = lightness.to(device())
            labels = labels.to(device())
            logits = net(lightness)
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        history.append({"epoch": epoch, "ce": round(mean_loss, 4)})
        print(f"epoch {epoch}/{epochs} ce {mean_loss:.4f}", flush=True)
    dest = out_path or WEIGHTS_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), dest)
    report = {
        "weights": str(dest),
        "device": str(device()),
        "n_train": len(train_paths),
        "epochs": epochs,
        "size": size,
        "history": history,
        "source": "COCO val2017 subset, Lab U-Net classifying ab bins from L",
        "decode": "annealed mean over 16x16 ab bins",
        "class_weights": "inverse sqrt frequency so rare colors are not ignored",
    }
    (ROOT / "eval" / "train_unet.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
