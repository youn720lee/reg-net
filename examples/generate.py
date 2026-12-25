"""Inpaint a user-selected region of a normal image."""

import argparse
from pathlib import Path

from regnet import generate, load_generator


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("mask", help="Nonzero pixels indicate the region to fill")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--normal", action="store_true", help="Bypass the defect residuals")
    parser.add_argument("--output", type=Path, default=Path("output/generated.png"))
    args = parser.parse_args()
    generator, size = load_generator(args.checkpoint, device=args.device)
    output = generate(generator, args.image, args.mask, image_size=size, defect=not args.normal)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.output)
    print(args.output)
