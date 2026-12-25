"""Generation and defect-guidance terms of the REG-Net objective (§3.4)."""

import torch
from torch import Tensor
from torch.nn import functional as F


def _aligned(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    if a.ndim != 4 or a.shape != b.shape:
        raise ValueError("Expected two BCHW tensors of the same shape")
    # Accumulate moments and compute logarithms in at least single precision.
    dtype = torch.float64 if torch.float64 in (a.dtype, b.dtype) else torch.float32
    return a.to(dtype), b.to(dtype)


def negative_ssim(prediction: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    """Negative mean SSIM with an 11×11 Gaussian window for images in [0, 1]."""
    x, y = _aligned(prediction, target)
    with torch.autocast(device_type=x.device.type, enabled=False):
        axis = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
        kernel = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0)
        # Apply the same separable Gaussian to all five raw moments per channel.
        moments = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
        n = moments.size(1)
        weights = kernel.reshape(1, 1, 1, 11).expand(n, 1, 1, 11)
        moments = F.pad(moments, (5, 5, 5, 5), mode="replicate")
        moments = F.conv2d(moments, weights, groups=n)
        moments = F.conv2d(moments, weights.transpose(2, 3), groups=n)
        mx, my, exx, eyy, exy = moments.chunk(5, dim=1)
        vx = exx - mx.square()
        vy = eyy - my.square()
        cov = exy - mx * my
        c1, c2 = 0.01**2, 0.03**2
        luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
        structure = (2 * cov + c2) / (vx + vy + c2)
        score = luminance * structure
        if mask is None:
            return -score.mean()
        # A small defect should not be diluted by the unchanged image exterior.
        if mask.shape != x[:, :1].shape:
            raise ValueError("Expected a B1HW mask aligned to the prediction")
        weight = mask.to(x)
        area = weight.sum(dim=(1, 2, 3))
        if (area <= 0).any():
            raise ValueError("Each SSIM mask must contain at least one hole pixel")
        local = (score.mean(1, keepdim=True) * weight).sum(dim=(1, 2, 3))
        return -(local / area).mean()


def defect_guided_loss(fg: Tensor, fcls: Tensor) -> Tensor:
    """Mean KL(generation || classification) over the batch, as in Eq. (3).

    Channel softmax converts signed pooled features to distributions. Keeping
    both branches in log space avoids divisions by small probabilities.
    """
    fg, fcls = _aligned(fg, fcls)
    log_g = F.log_softmax(fg.mean(dim=(2, 3)), dim=1)
    log_cls = F.log_softmax(fcls.mean(dim=(2, 3)), dim=1)
    return F.kl_div(log_cls, log_g, reduction="batchmean", log_target=True)
