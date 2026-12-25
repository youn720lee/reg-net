"""Load only the branch needed for the requested task."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from .data import load_image, load_mask
from .models import Classifier, InpaintingGenerator, make_generator


def read_checkpoint(path: str | Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "regnet-v1":
        raise ValueError(f"Unrecognized REG-Net checkpoint: {path}")
    return state


def build_model(
    checkpoint: str | Path | None = None,
    *,
    device: str = "cpu",
    variant: str = "tiny",
    image_size: int = 256,
) -> Classifier:
    """Build the classifier from a training or deployment checkpoint, or from scratch."""
    if checkpoint is None:
        return Classifier(variant, image_size).to(device).eval()
    state = read_checkpoint(checkpoint)
    if "classifier" not in state:
        raise ValueError("This checkpoint has no trained classifier")
    model = Classifier(state["variant"], state["image_size"])
    model.load_state_dict(state["classifier"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model: Classifier, image: str | Path | Image.Image) -> dict:
    """Classify an RGB image without a mask. Scores are softmax probabilities."""
    x = load_image(image, model.image_size).unsqueeze(0).to(model.mean.device)
    scores = model.eval()(x).softmax(dim=-1)[0]
    return {
        "label": ("good", "defect")[scores.argmax().item()],
        "defect_probability": scores[1].item(),
    }


def load_generator(
    checkpoint: str | Path, *, device: str = "cpu"
) -> tuple[InpaintingGenerator, int]:
    state = read_checkpoint(checkpoint)
    if "generator" not in state or state["stage"] == "pretrain":
        raise ValueError("Use a joint or separate training checkpoint for defect generation")
    generator = make_generator(state["variant"])
    generator.load_state_dict(state["generator"])
    return generator.to(device).eval(), state["image_size"]


@torch.inference_mode()
def generate(
    generator: InpaintingGenerator,
    image: str | Path | Image.Image,
    mask: str | Path | Image.Image,
    *,
    image_size: int = 256,
    defect: bool = True,
) -> Image.Image:
    """Inpaint a nonzero hole at model resolution, optionally bypassing defect adapters."""
    device = next(generator.parameters()).device
    x = load_image(image, image_size).unsqueeze(0).to(device)
    hole = load_mask(mask, image_size).unsqueeze(0).to(device)
    output, _ = generator.eval()(x, hole, defect=defect)
    return to_pil_image(output[0].clamp(0, 1).cpu())
