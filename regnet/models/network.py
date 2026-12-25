"""Training graph (Fig. 2) and the independent inference graph (§3.5)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.models.convnext import CNBlockConfig, ConvNeXt, LayerNorm2d

from ..configs import PRESETS
from .criterion import defect_guided_loss, negative_ssim
from .fusion import AttentionFusion
from .generator import InpaintingGenerator


def make_generator(variant: str) -> InpaintingGenerator:
    cfg = PRESETS[variant]
    return InpaintingGenerator(cfg.channels, cfg.generator_width)


class Classifier(nn.Module):
    """ConvNeXt with a residual projection and one shared binary head."""

    def __init__(self, variant: str = "tiny", image_size: int = 256, pretrained: bool = False):
        super().__init__()
        if image_size < 32 or image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        cfg = PRESETS[variant]
        self.variant, self.image_size = variant, image_size
        if variant == "tiny":
            weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            backbone = convnext_tiny(weights=weights)
        else:
            if pretrained:
                raise ValueError("ImageNet initialization requires the tiny preset")
            stages = [
                CNBlockConfig(width, next_width, depth)
                for width, next_width, depth in zip(cfg.widths, (*cfg.widths[1:], None), cfg.depths)
            ]
            backbone = ConvNeXt(stages)
        self.encoder = backbone.features
        self.project = nn.Sequential(
            LayerNorm2d(cfg.widths[-1]), nn.Conv2d(cfg.widths[-1], cfg.channels, 1)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.LayerNorm(cfg.channels),
            nn.Linear(cfg.channels, 2),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def features(self, image: Tensor) -> Tensor:
        x = (image - self.mean) / self.std
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i == 1:
                shallow = x
        deep = self.project(x)
        return shallow + F.interpolate(
            deep, size=shallow.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, image: Tensor) -> Tensor:
        return self.head(self.features(image))


class REGNet(nn.Module):
    """One binary model per defect type. Forward always uses only the classifier."""

    def __init__(
        self, classifier: Classifier, generator: InpaintingGenerator, *, attention: bool = True
    ):
        super().__init__()
        self.classifier = classifier
        self.generator = generator
        self.fusion = AttentionFusion(PRESETS[classifier.variant].channels) if attention else None

    def forward(self, image: Tensor) -> Tensor:
        return self.classifier(image)

    def joint_loss(
        self, images: Tensor, masks: Tensor, labels: Tensor, alpha: float
    ) -> dict[str, Tensor]:
        """Eq. (4). Each batch contains both normal and defective samples."""
        completed, fg = self.generator(images, masks)
        fcls = self.classifier.features(images)
        fg = F.adaptive_avg_pool2d(fg, fcls.shape[-2:])
        fused = self.fusion(fg, fcls) if self.fusion is not None else (fg + fcls) * 0.5
        logits = self.classifier.head(fused)
        cls = F.cross_entropy(logits, labels)
        # The residuals should learn defects. The normal path was trained in stage 1.
        positives = labels == 1
        gen = negative_ssim(completed[positives], images[positives], masks[positives])
        dr = defect_guided_loss(fg, fcls)
        return {"total": cls + gen + alpha * dr, "cls": cls, "gen": gen, "dr": dr}
