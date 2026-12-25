"""MISF-inspired semantic and image filtering for REG-Net (Figure 3)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _filter3x3(x: Tensor, kernels: Tensor) -> Tensor:
    """Apply one spatially varying 3x3 kernel per pixel, shared across channels."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    # Slices are views. Avoid materializing nine copies of the semantic features.
    result = kernels[:, :1] * padded[:, :, :h, :w]
    for index in range(1, 9):
        row, col = divmod(index, 3)
        result = result + kernels[:, index : index + 1] * padded[:, :, row : row + h, col : col + w]
    return result


def _conv(inputs: int, outputs: int, *, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=dilation, dilation=dilation),
        nn.GroupNorm(1, outputs),
        nn.GELU(),
    )


def _resize(x: Tensor, reference: Tensor) -> Tensor:
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class _Branch(nn.Module):
    """A shallow skip path and a dilated encoder for context inside large holes."""

    def __init__(self, width: int):
        super().__init__()
        self.stem = _conv(4, width, stride=2)
        self.encoder = nn.Sequential(
            _conv(width, 2 * width, stride=2),
            *(_conv(2 * width, 2 * width, dilation=d) for d in (1, 2, 4, 8)),
        )
        self.decoder = _conv(3 * width, width)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        skip = self.stem(x)
        return self.encoder(skip), skip

    def decode(self, x: Tensor, skip: Tensor) -> Tensor:
        return self.decoder(torch.cat((_resize(x, skip), skip), dim=1))


def _adapter(inputs: int, width: int, outputs: int) -> nn.Sequential:
    block = nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(width, outputs, 1),
    )
    # Begin close to the normal reconstruction while keeping both layers trainable.
    nn.init.normal_(block[-1].weight, std=1e-3)
    nn.init.zeros_(block[-1].bias)
    # Bound the update so classification gradients cannot drive the frozen RGB
    # decoder arbitrarily far from its normal operating range.
    block.append(nn.Tanh())
    return block


class InpaintingGenerator(nn.Module):
    """Reconstruct masked RGB images and expose the full-resolution feature Fg.

    Stage 1 learns the two branches with defect=False. In stage 2, freeze_backbone()
    keeps those weights fixed while two residual adapters specialize to one defect.
    """

    def __init__(self, channels: int = 96, width: int = 32):
        super().__init__()
        self.kernel = _Branch(width)
        self.semantic = _Branch(width)
        self.semantic_kernel = nn.Conv2d(4 * width, 9, 1)
        self.image_kernel = nn.Conv2d(width + 4, 9, 3, padding=1)
        self.features = _conv(width + 4, channels)
        self.rgb = nn.Conv2d(channels, 3, 3, padding=1)
        self.adapters = nn.ModuleDict(
            {
                "semantic": _adapter(2 * width, width, 2 * width),
                "image": _adapter(width + 4, width, channels),
            }
        )

    def freeze_backbone(self) -> None:
        """Only optimize defect residuals when fine-tuning a pretrained generator."""
        self.requires_grad_(False)
        self.adapters.requires_grad_(True)

    def forward(
        self, image: Tensor, mask: Tensor, *, defect: bool | Tensor = True
    ) -> tuple[Tensor, Tensor]:
        """Accept BCHW RGB in [0, 1], B1HW holes (1 = missing) and a scalar or B flags."""
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must have shape [B, 3, H, W]")
        if mask.shape != image[:, :1].shape:
            raise ValueError("mask must have shape [B, 1, H, W] matching image")
        hole = mask.to(device=image.device, dtype=torch.bool)
        missing = hole.to(image.dtype)
        x = torch.cat((image.masked_fill(hole, 0), missing), dim=1)

        gate = None
        if isinstance(defect, Tensor):
            if defect.shape != (image.shape[0],):
                raise ValueError("defect must be a bool or one flag per image")
            gate = missing * defect.to(missing)[:, None, None, None]
        elif defect:
            gate = missing

        k, k_skip = self.kernel.encode(x)
        s, s_skip = self.semantic.encode(x)
        weights = self.semantic_kernel(torch.cat((k, s), dim=1)).softmax(dim=1)
        filtered = _filter3x3(s, weights)
        if gate is not None:
            coarse = F.adaptive_max_pool2d(gate, filtered.shape[-2:])
            filtered = filtered + coarse * self.adapters["semantic"](filtered)

        decoded = torch.cat((_resize(self.semantic.decode(filtered, s_skip), x), x), dim=1)
        features = self.features(decoded)
        if gate is not None:
            features = features + gate * self.adapters["image"](decoded)

        context = torch.cat((_resize(self.kernel.decode(k, k_skip), x), x), dim=1)
        weights = self.image_kernel(context).softmax(dim=1)
        rgb = _filter3x3(self.rgb(features).sigmoid(), weights)
        return torch.where(hole, rgb, image), features
