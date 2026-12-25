"""MVTec AD splits and inputs for REG-Net (Sections 4.1 and 4.2)."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


@dataclass
class Split:
    root: Path
    train_good: list[Path]
    test_good: list[Path]
    train_defect: list[Path]
    test_defect: list[Path]

    def manifest(self) -> dict[str, list[str]]:
        """Record membership without tying an experiment to a local data directory."""
        return {
            name: sorted(path.relative_to(self.root).as_posix() for path in getattr(self, name))
            for name in ("train_good", "test_good", "train_defect", "test_defect")
        }


def _images(folder: Path) -> list[Path]:
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing MVTec AD directory: {folder}")
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    if not paths:
        raise ValueError(f"No images found in {folder}")
    return sorted(paths, key=lambda p: p.name)


def make_split(
    root: str | Path, category: str, defect: str, partition: int = 1, seed: int = 42
) -> Split:
    """Keep the official good split and sample one third of one defect type for training.

    P1 through P5 are independent random splits, so a file may appear in the
    training sets of multiple partitions. Within a partition, train and test
    must be disjoint. The split does not read any annotations.
    """
    if partition not in range(1, 6):
        raise ValueError("partition must be in 1..5")
    for name in (category, defect):
        if not name or name == ".." or Path(name).name != name:
            raise ValueError(f"Expected a single MVTec AD directory name, got {name!r}")
    if defect.lower() == "good":
        raise ValueError("Select a defect type, not the 'good' directory")

    root = Path(root).expanduser().resolve()
    base = root / category
    train_good = _images(base / "train" / "good")
    test_good = _images(base / "test" / "good")
    defects = _images(base / "test" / defect)
    if len(defects) < 2:
        raise ValueError(f"Need at least two {category}/{defect} images for train and test")
    random.Random(seed + partition - 1).shuffle(defects)
    n_train = max(1, len(defects) // 3)
    train_defect, test_defect = defects[:n_train], defects[n_train:]
    train_files = {p.resolve() for p in train_good + train_defect}
    if any(p.resolve() in train_files for p in test_good + test_defect):
        raise ValueError("A file belongs to both train and test in this partition")
    return Split(root, train_good, test_good, train_defect, test_defect)


def _read(source: str | Path | Image.Image, mode: str) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert(mode)
    with Image.open(source) as image:
        return image.convert(mode)


def load_image(path_or_PIL: str | Path | Image.Image, image_size: int = 256) -> torch.Tensor:
    """Return a float RGB tensor of shape (3, H, W) in [0, 1]."""
    image = _read(path_or_PIL, "RGB")
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return pil_to_tensor(resized).float().div_(255)


def load_mask(path_or_PIL: str | Path | Image.Image, image_size: int = 256) -> torch.Tensor:
    """Return a binary (1, H, W) hole mask. Preserve even single-pixel defects."""
    mask = pil_to_tensor(_read(path_or_PIL, "L")).gt(0).float()
    return F.adaptive_max_pool2d(mask, (image_size, image_size))


def _rectangle(size: int) -> torch.Tensor:
    """Draw a random hole using the DataLoader worker's torch RNG."""
    h, w = torch.randint(max(1, size // 8), max(1, size // 2) + 1, (2,)).tolist()
    y = torch.randint(size - h + 1, ()).item()
    x = torch.randint(size - w + 1, ()).item()
    mask = torch.zeros(1, size, size)
    mask[:, y : y + h, x : x + w] = 1
    return mask


class ImageDataset(Dataset):
    """Classification inputs. Evaluation needs neither masks nor a generator."""

    def __init__(self, paths: Iterable[str | Path], image_size: int = 256):
        self.paths = [Path(p) for p in paths]
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index]
        return {
            "image": load_image(path, self.image_size),
            "label": int(path.parent.name != "good"),
            "path": str(path),
        }


class MVtecDataset(ImageDataset):
    """Training pairs. Good images use random holes and defects use annotated masks."""

    def __getitem__(self, index: int) -> dict:
        sample = super().__getitem__(index)
        if sample["label"]:
            path = self.paths[index]
            mask_path = (
                path.parents[2] / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
            )
            mask = load_mask(mask_path, self.image_size)
            if not mask.any():
                raise ValueError(f"Empty defect mask: {mask_path}")
        else:
            mask = _rectangle(self.image_size)
        return {**sample, "mask": mask}
