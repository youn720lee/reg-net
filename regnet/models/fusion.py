"""Attention-based fusion of the two training branches (Fig. 4)."""

import math

import torch
from torch import Tensor, nn


def _width(k: int, index: int) -> int:
    """Use the largest n such that 2**n divides this 1-based layer index."""
    n = (index & -index).bit_length() - 1
    return round(k * 1.6**n)


class _AttentionBlock(nn.Module):
    """Four convolutions with a spatial LSTM and a residual middle pair."""

    def __init__(self, inputs: int, channels: int, *, vertical: bool):
        super().__init__()
        self.vertical = vertical
        # Choose k so the fourth harmonic width is close to the fixed output.
        k = max(1, round(channels / 1.6**2))
        first, middle, last = (_width(k, i) for i in range(1, 4))
        self.entry = nn.Sequential(nn.Conv2d(inputs, first, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(first, first, batch_first=True)
        self.residual = nn.Sequential(
            nn.Conv2d(first, middle, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(middle, last, 3, padding=1),
        )
        # Interpret the sqrt(cin / cout) in §3.3 as a fraction of cin.
        bottleneck = max(1, round(last * math.sqrt(last / channels)))
        self.exit = nn.Sequential(
            nn.Conv2d(last, bottleneck, 1),
            nn.ReLU(),
            nn.Conv2d(bottleneck, channels, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.entry(x)
        # Treat each row (or column) as an independent sequence. No state
        # crosses image boundaries, and sequence length grows only with one axis.
        if self.vertical:
            x = x.transpose(2, 3)
        b, c, h, w = x.shape
        lines, _ = self.lstm(x.permute(0, 2, 3, 1).reshape(b * h, w, c))
        x = lines.reshape(b, h, w, c).permute(0, 3, 1, 2)
        if self.vertical:
            x = x.transpose(2, 3)
        return self.exit(x + self.residual(x))


class AttentionFusion(nn.Module):
    """Learn one generation weight per channel and location of aligned BCHW maps."""

    def __init__(self, channels: int = 96):
        super().__init__()
        self.channels = channels
        self.rows = _AttentionBlock(2 * channels, channels, vertical=False)
        self.columns = _AttentionBlock(3 * channels, channels, vertical=True)
        self.skip1 = nn.Conv2d(2 * channels, channels, 1)
        self.skip2 = nn.Conv2d(3 * channels, channels, 1)

    def forward(self, fg: Tensor, fcls: Tensor) -> Tensor:
        if fg.ndim != 4 or fg.shape != fcls.shape or fg.size(1) != self.channels:
            raise ValueError(f"Expected matching BCHW features with {self.channels} channels")
        pair = torch.cat((fg, fcls), dim=1)
        dense = torch.cat((pair, self.rows(pair)), dim=1)
        gate = torch.sigmoid(self.skip1(pair) + self.skip2(dense) + self.columns(dense))
        return gate * fg + (1 - gate) * fcls
