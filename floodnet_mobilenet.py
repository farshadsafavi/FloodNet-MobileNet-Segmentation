"""MobileNetV2/V3 U-Net reimplementation for FloodNet semantic segmentation.

Implements UMBV2 (MobileNetV2 encoder) and UMBV3 (MobileNetV3-Small encoder)
from Safavi and Rahnemoonfar, IEEE JSTARS (2023).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, MobileNet_V3_Small_Weights
from torchvision.models import mobilenet_v2, mobilenet_v3_small
from torchvision.transforms import functional as TF


FLOODNET_CLASSES = (
    "background", "building-flooded", "building-non-flooded", "road-flooded",
    "road-non-flooded", "water", "tree", "vehicle", "pool", "grass",
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    image_dir: str
    mask_dir: str
    output_dir: str = "outputs/umbv2"
    architecture: str = "umbv2"
    height: int = 704
    width: int = 1056
    batch_size: int = 2
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 19
    num_classes: int = 10
    pretrained: bool = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_ids(image_dir: str | Path) -> list[str]:
    ids = sorted(p.stem for p in Path(image_dir).glob("*.jpg"))
    if not ids:
        raise FileNotFoundError(f"No .jpg images found in {image_dir}")
    return ids


def split_ids(ids: Iterable[str], seed: int = 19) -> tuple[list[str], list[str], list[str]]:
    """Use a deterministic 76.5/13.5/10 train/validation/test split."""
    ids = list(ids)
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n_test = max(1, int(np.ceil(0.10 * len(ids))))
    trainval = ids[n_test:]
    n_val = max(1, int(np.ceil(0.15 * len(trainval))))
    return trainval[n_val:], trainval[:n_val], ids[:n_test]


class FloodNetDataset(Dataset):
    def __init__(self, image_dir: str | Path, mask_dir: str | Path,
                 ids: Iterable[str], size: tuple[int, int] = (704, 1056),
                 augment: bool = False) -> None:
        self.image_dir, self.mask_dir = Path(image_dir), Path(mask_dir)
        self.ids, self.size, self.augment = list(ids), size, augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_id = self.ids[index]
        image = Image.open(self.image_dir / f"{sample_id}.jpg").convert("RGB")
        mask = Image.open(self.mask_dir / f"{sample_id}_lab.png").convert("L")
        image = TF.resize(image, self.size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.size, interpolation=TF.InterpolationMode.NEAREST)
        if self.augment and random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        image = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        return image, torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())


class MobileNetEncoder(nn.Module):
    """Return the last feature map at each of five spatial scales."""
    def __init__(self, architecture: str, pretrained: bool = True) -> None:
        super().__init__()
        if architecture == "umbv2":
            weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.features = mobilenet_v2(weights=weights).features
        elif architecture == "umbv3":
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.features = mobilenet_v3_small(weights=weights).features
        else:
            raise ValueError("architecture must be 'umbv2' or 'umbv3'")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        stages: list[torch.Tensor] = []
        previous_size = x.shape[-2:]
        for layer in self.features:
            x = layer(x)
            if x.shape[-2:] != previous_size:
                stages.append(x)
                previous_size = x.shape[-2:]
            else:
                stages[-1] = x
        if len(stages) != 5:
            raise RuntimeError(f"Expected five encoder scales, found {len(stages)}")
        return stages


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((x, skip), dim=1))


class UNetMobileNet(nn.Module):
    def __init__(self, architecture: str = "umbv2", num_classes: int = 10,
                 pretrained: bool = True) -> None:
        super().__init__()
        self.architecture, self.num_classes = architecture, num_classes
        self.encoder = MobileNetEncoder(architecture, pretrained)
        was_training = self.encoder.training
        self.encoder.eval()
        with torch.no_grad():
            channels = [f.shape[1] for f in self.encoder(torch.zeros(1, 3, 64, 64))]
        self.encoder.train(was_training)
        decoder_channels = (256, 128, 64, 32)
        blocks, current = [], channels[-1]
        for skip, out in zip(reversed(channels[:-1]), decoder_channels):
            blocks.append(DecoderBlock(current, skip, out))
            current = out
        self.decoder = nn.ModuleList(blocks)
        self.classifier = nn.Conv2d(current, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        features = self.encoder(x)
        x = features[-1]
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            x = block(x, skip)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.classifier(x)


class ConfusionMatrix:
    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        pred, target = logits.argmax(1).detach().cpu().flatten(), targets.detach().cpu().flatten()
        valid = (target >= 0) & (target < self.num_classes)
        bins = self.num_classes * target[valid] + pred[valid]
        self.matrix += torch.bincount(bins, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes)

    def compute(self) -> dict[str, object]:
        matrix = self.matrix.float()
        intersection = matrix.diag()
        union = matrix.sum(1) + matrix.sum(0) - intersection
        iou = torch.full((self.num_classes,), torch.nan)
        iou[union > 0] = intersection[union > 0] / union[union > 0]
        return {"pixel_accuracy": (intersection.sum() / matrix.sum().clamp_min(1)).item(),
                "mean_iou": torch.nanmean(iou).item(), "per_class_iou": iou.tolist()}


@torch.no_grad()
def evaluate(model: UNetMobileNet, loader: DataLoader, device: torch.device) -> dict[str, object]:
    model.eval()
    meter, total_loss = ConfusionMatrix(model.num_classes), 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        total_loss += F.cross_entropy(logits, masks).item()
        meter.update(logits, masks)
    metrics = meter.compute()
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


def train(config: TrainConfig) -> tuple[UNetMobileNet, dict[str, list[dict[str, object]]]]:
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids, test_ids = split_ids(discover_ids(config.image_dir), config.seed)
    size = (config.height, config.width)
    train_loader = DataLoader(FloodNetDataset(config.image_dir, config.mask_dir, train_ids, size, True),
                              config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(FloodNetDataset(config.image_dir, config.mask_dir, val_ids, size),
                            config.batch_size, shuffle=False, num_workers=config.num_workers)
    model = UNetMobileNet(config.architecture, config.num_classes, config.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (output_dir / "split.json").write_text(json.dumps(
        {"train": train_ids, "val": val_ids, "test": test_ids}, indent=2))
    history: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    best_miou = -1.0
    for epoch in range(config.epochs):
        model.train()
        meter, running_loss = ConfusionMatrix(config.num_classes), 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            meter.update(logits, masks)
        scheduler.step()
        train_metrics = meter.compute()
        train_metrics["loss"] = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate(model, val_loader, device)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        print(f"Epoch {epoch + 1:02d}/{config.epochs}: train mIoU={train_metrics['mean_iou']:.4f}, "
              f"val mIoU={val_metrics['mean_iou']:.4f}")
        if float(val_metrics["mean_iou"]) > best_miou:
            best_miou = float(val_metrics["mean_iou"])
            torch.save({"model_state_dict": model.state_dict(), "config": asdict(config),
                        "val_metrics": val_metrics}, output_dir / "best.pt")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    return model, history


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train UMBV2 or UMBV3 on FloodNet")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--architecture", choices=("umbv2", "umbv3"), default="umbv2")
    parser.add_argument("--output-dir", default="outputs/umbv2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1056)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    values = vars(args)
    values["pretrained"] = not values.pop("no_pretrained")
    return TrainConfig(**values)


if __name__ == "__main__":
    train(parse_args())
