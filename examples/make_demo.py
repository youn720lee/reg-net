"""Render a small synthetic MVTec-style dataset for trying the REG-Net workflow."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def noise(rng, size, cells):
    """Bilinearly interpolate a grid of independent random values."""
    grid = rng.standard_normal((cells + 1, cells + 1), dtype=np.float32)
    u = np.arange(size, dtype=np.float32) * cells / size
    i = u.astype(np.int32)
    t = (u - i).astype(np.float32)
    rows = grid[:, i] * (1 - t) + grid[:, i + 1] * t
    return rows[i] * (1 - t[:, None]) + rows[i + 1] * t[:, None]


def peak(x, width):
    return np.exp(-((x / width) ** 2))


def crater(rng, x, y, angle, size):
    """Irregular depression with a raised lip and a fractured, shaded interior."""
    x = (x - 0.282 * np.cos(angle)) / rng.uniform(0.065, 0.072)
    y = (y - 0.282 * np.sin(angle)) / rng.uniform(0.053, 0.065)
    folds = noise(rng, size, 36)
    grit = noise(rng, size, 135)
    cut = np.hypot(x, y) + 0.085 * folds + 0.038 * grit
    cut += 0.07 * np.cos(5 * np.arctan2(y, x) + angle)
    facing = np.clip(0.5 + 0.32 * x + 0.38 * y, 0, 1)
    floor = 29 + 10 * folds + 8 * grit + 6 * noise(rng, size, size)
    floor += 95 * facing**2 * peak(cut - 0.77, 0.18)
    lip = 115 + 137 * (1 - facing) + 23 * grit
    rim = peak(cut - 0.99, 0.11)
    value = floor * (1 - rim) + lip * rim
    alpha = np.clip((1.13 - cut) / 0.08, 0, 1)
    return value, alpha


def render(rng, size, pit_angle=None):
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size - 0.5
    x, y = np.meshgrid(axis - rng.uniform(-0.012, 0.012), axis - rng.uniform(-0.025, -0.005))
    y /= rng.uniform(0.93, 0.98)
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    outer = rng.uniform(0.392, 0.402)
    inner = rng.uniform(0.151, 0.163)
    thickness = rng.uniform(0.029, 0.042)
    lower = np.hypot(x, y - thickness)
    grain = noise(rng, size, size)
    cloudy = noise(rng, size, 5)

    # A soft cast shadow and a dark contact line on the slate work surface.
    slate = 39 - 12 * (x + y) + 1.5 * cloudy + 3.2 * grain
    distance = np.hypot(x - 0.025, y - thickness - 0.024)
    shade = np.clip((outer + 0.064 - distance) / 0.09, 0, 1)
    base = slate * (1 - 0.67 * shade - 0.24 * peak(lower - outer, 0.013))

    # Turning grooves catch strip lights at different angles across the face.
    phi = a + rng.uniform(0.48, 0.95)
    strip = np.sin(phi)
    shine = 74 * peak(strip, 0.48) + 39 * peak(strip + 0.17, 0.13)
    shine += 42 * peak(np.cos(phi + 0.32), 0.23)
    grooves = 6 * np.sin(r * rng.uniform(690, 960))
    grooves += 3 * np.sin(386 * r + 0.5 * cloudy) + 2.5 * np.sin(r * 150)
    profile = rng.standard_normal(size, dtype=np.float32)
    grooves += 7 * profile[(r * size * 1.4).astype(int).clip(max=size - 1)]
    steel = 142 + shine - 23 * strip**2 - 21 * y + 2 * cloudy + grooves + 4.5 * grain
    steel -= 31 * peak(r - inner - 0.031, 0.002) + 31 * peak(r - outer + 0.02, 0.002)
    steel += 24 * peak(r - inner - 0.034, 0.002) + 22 * peak(r - outer + 0.024, 0.002)

    # Bevels and sidewalls reflect a different part of the environment.
    for edge, light in ((r - inner, strip), (outer - r, -strip)):
        bevel = 127 + 101 * light + 34 * np.cos(380 * edge) + 4 * grain
        fraction = np.clip(0.5 + (0.013 - edge) * size, 0, 1)
        steel = steel * (1 - fraction) + bevel * fraction
        steel += 51 * peak(edge - 0.012, 0.0023) - 47 * peak(edge - 0.015, 0.0018)
    wall = 52 + 83 * peak(np.cos(phi - 0.31), 0.25) + 37 * peak(strip, 0.22)
    wall += 5 * np.sin(670 * lower) + 3 * grain + 23 * peak(lower - outer, 0.0025)
    # Fractional coverage keeps circular edges smooth even in a small render.
    under = np.clip(0.5 + size * np.minimum(outer - lower, lower - inner), 0, 1)
    top = np.clip(0.5 + size * np.minimum(outer - r, r - inner), 0, 1)
    surface = base * (1 - under) + wall * np.where(r < inner, 0.65, 1.0) * under
    surface = surface * (1 - top) + steel * top
    mask = None
    if pit_angle is not None:
        value, alpha = crater(rng, x, y, pit_angle, size)
        alpha *= top == 1
        surface = surface * (1 - alpha) + value * alpha
        mask = Image.fromarray((alpha > 0).astype(np.uint8) * 255)

    color = np.stack([surface * 0.965 - 2, surface, surface * 1.035 + 4], axis=-1)
    return Image.fromarray(color.clip(0, 255).astype(np.uint8)), mask


def make_demo(root: Path, size: int = 384, seed: int = 23) -> None:
    if size < 32:
        raise ValueError("Use a resolution of at least 32 pixels")
    rng = np.random.default_rng(seed)
    category = root / "washer"
    masks = category / "ground_truth" / "pit"
    masks.mkdir(parents=True, exist_ok=True)
    for split, count in (("train/good", 24), ("test/good", 8), ("test/pit", 15)):
        folder = category / split
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            angle = None
            if split == "test/pit":
                angle = -0.68 if index == 0 else rng.uniform(-np.pi, np.pi)
            image, mask = render(rng, size, angle)
            image.save(folder / f"{index:03d}.png")
            if mask is not None:
                mask.save(masks / f"{index:03d}_mask.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/demo"))
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    make_demo(args.root, args.size, args.seed)
