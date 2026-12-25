"""Model presets. Only the shared 96-channel interface is specified in the paper."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    channels: int
    generator_width: int
    widths: tuple[int, ...]
    depths: tuple[int, ...]


PRESETS = {
    "tiny": ModelConfig(96, 32, (96, 192, 384, 768), (3, 3, 9, 3)),
    # Same operations with fewer channels and blocks for offline checks.
    "smoke": ModelConfig(16, 8, (16, 32, 48, 64), (1, 1, 1, 1)),
}
