"""Epoch scheduling for per-defect REG-Net experiments."""

from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import ImageDataset, MVtecDataset, Split
from .models import Classifier, InpaintingGenerator, REGNet
from .models.criterion import negative_ssim


def save_state(path: Path, **state) -> None:
    temp = path.with_suffix(".tmp")
    torch.save({"format": "regnet-v1", **state}, temp)
    temp.replace(path)


def _update(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def inpaint_epoch(generator, loader, optimizer, device, *, defect=False) -> float:
    generator.train()
    total = 0.0
    for batch in loader:
        x, mask = batch["image"].to(device), batch["mask"].to(device)
        prediction, _ = generator(x, mask, defect=defect)
        loss = negative_ssim(prediction, x, mask if defect else None)
        _update(optimizer, loss)
        total += loss.item() * len(x)
    return total / len(loader.dataset)


class TrainingPairs(Dataset):
    """Pair each negative with a real defect and optionally add synthetic pairs."""

    def __init__(self, split: Split, image_size: int, *, masks: bool, augment: bool):
        self.good = ImageDataset(split.train_good, image_size)
        dataset = MVtecDataset if masks else ImageDataset
        self.defects = dataset(split.train_defect, image_size)
        self.count = max(len(self.good), len(self.defects))
        self.augment = augment
        # Two passes in every mode give an equal number of classifier updates.
        # The second pass replaces repeated positives with synthesized ones.
        self.assignment = torch.cat(
            [torch.randperm(self.count) % len(self.defects) for _ in range(2)]
        ).tolist()

    def __len__(self):
        return self.count * 2

    def __getitem__(self, i):
        index = i % self.count
        normal = self.good[index % len(self.good)]["image"]
        positive = self.defects[self.assignment[i]]
        sample = {
            "normal": normal,
            "positive": positive["image"],
            "synthesize": self.augment and i >= self.count,
        }
        if "mask" in positive:
            sample["mask"] = positive["mask"]
        return sample


def snapshot(generator: InpaintingGenerator) -> InpaintingGenerator:
    """Hold the last completed epoch fixed during augmentation (Fig. 2)."""
    return deepcopy(generator).requires_grad_(False).eval()


def train_epoch(
    model: Classifier | REGNet,
    loader: DataLoader,
    optimizer,
    device,
    *,
    alpha: float,
    teacher: InpaintingGenerator | None = None,
) -> dict[str, float]:
    model.train()
    totals = {}
    for batch in loader:
        good = batch["normal"].to(device)
        defect = batch["positive"].to(device)
        n = len(good)
        labels = torch.arange(2, device=device).repeat_interleave(n)
        if "mask" in batch:
            masks = batch["mask"].to(device)
            choose = batch["synthesize"].to(device)
            if choose.any():
                if teacher is None:
                    raise ValueError("Synthetic pairs need a frozen generator")
                with torch.no_grad():
                    defect[choose] = teacher(good[choose], masks[choose])[0]

        images = torch.cat((good, defect))
        if isinstance(model, REGNet):
            # Both labels receive the same mask distribution and adapter switch.
            losses = model.joint_loss(images, torch.cat((masks, masks)), labels, alpha)
        else:
            losses = {"total": F.cross_entropy(model(images), labels)}
        _update(optimizer, losses["total"])
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + value.item() * n

    return {name: total / len(loader.dataset) for name, total in totals.items()}


@torch.inference_mode()
def evaluate(model: Classifier, loader: DataLoader, device) -> dict:
    model.eval()
    confusion = torch.zeros(2, 2, dtype=torch.long)
    for batch in loader:
        prediction = model(batch["image"].to(device)).argmax(1).cpu()
        bins = torch.bincount(2 * batch["label"] + prediction, minlength=4)
        confusion += bins.reshape(2, 2)
    count = int(confusion.sum())
    return {
        "accuracy_pct": 100 * int(confusion.trace()) / count,
        "count": count,
        "confusion": confusion.tolist(),
    }
