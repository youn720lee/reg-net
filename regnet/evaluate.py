"""Evaluate a recorded split. Only the optional generation metrics require masks."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .api import read_checkpoint
from .data import ImageDataset, MVtecDataset, make_split
from .engine import evaluate
from .metrics import generation_metrics
from .models import Classifier, make_generator


@torch.inference_mode()
def measure_generation(state, split, device, count, batch_size):
    if "generator" not in state:
        raise ValueError("Generation metrics require a training checkpoint with a generator")
    if len(split.test_defect) < 2:
        raise ValueError("KID requires at least two held-out defects")
    size = state["image_size"]
    generator = make_generator(state["variant"]).to(device).eval()
    generator.load_state_dict(state["generator"])
    # Every synthetic sample uses a training normal and a training mask.
    sources = ImageDataset(split.train_good, size)
    masks = MVtecDataset(split.train_defect, size)
    rng = torch.Generator().manual_seed(state["seed"] + state["partition"] - 1)
    indices = torch.randperm(len(sources) * len(masks), generator=rng)[:count].tolist()
    if len(indices) < 2:
        raise ValueError("Need at least two distinct (normal, mask) pairs")
    generated = []
    for start in range(0, len(indices), batch_size):
        pairs = [divmod(i, len(masks)) for i in indices[start : start + batch_size]]
        x = torch.stack([sources[i]["image"] for i, _ in pairs]).to(device)
        holes = torch.stack([masks[j]["mask"] for _, j in pairs]).to(device)
        generated.append(generator(x, holes)[0])
    references = ImageDataset(split.test_defect, size)
    real = torch.stack([sample["image"] for sample in references]).to(device)
    return generation_metrics(real, torch.cat(generated), batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--generate",
        type=int,
        default=0,
        metavar="N",
        help="Also compute KID and clustered LPIPS on up to N unique pairs",
    )
    parser.add_argument("--output", type=Path, help="Save a JSON report here")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.generate < 0 or args.generate == 1:
        parser.error("Use a positive batch size and --generate 0 or N >= 2")
    state = read_checkpoint(args.checkpoint)
    if "classifier" not in state:
        parser.error("Use a training or classifier checkpoint")
    split = make_split(
        args.root, state["category"], state["defect"], state["partition"], state["seed"]
    )
    if split.manifest() != state["split"]:
        raise ValueError("The data files differ from the recorded split")
    classifier = Classifier(state["variant"], state["image_size"]).to(args.device)
    classifier.load_state_dict(state["classifier"])
    test = ImageDataset(split.test_good + split.test_defect, state["image_size"])
    results = evaluate(classifier, DataLoader(test, batch_size=args.batch_size), args.device)
    if args.generate:
        results.update(
            measure_generation(state, split, args.device, args.generate, args.batch_size)
        )
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
