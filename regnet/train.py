"""Two-stage training and Table 2 ablations. Run python -m regnet.train --help."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .api import read_checkpoint
from .configs import PRESETS
from .data import ImageDataset, MVtecDataset, make_split
from .engine import TrainingPairs, evaluate, inpaint_epoch, save_state, snapshot, train_epoch
from .models import Classifier, REGNet, make_generator


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--category", default="hazelnut")
    parser.add_argument("--defect", default="crack")
    parser.add_argument("--partition", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--mode", choices=["joint", "mean", "separate", "baseline"], default="joint"
    )
    parser.add_argument("--variant", choices=PRESETS, default="tiny")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--imagenet", action="store_true", help="Initialize ConvNeXt-Tiny from ImageNet"
    )
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument(
        "--epochs", type=int, default=30, help="Total classifier epochs, including resumed epochs"
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Even number of images per step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--generator-lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--pretrained-generator", type=Path, help="Reuse a stage-1 generator.pth")
    start.add_argument("--resume", type=Path, help="Continue from a stage-2 checkpoint.pth")
    start.add_argument("--pretrain-only", action="store_true", help="Use only category/train/good")
    args = parser.parse_args()
    if args.image_size < 32 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("--batch-size must be even and at least 2")
    if min(args.epochs, args.pretrain_epochs, args.lr, args.generator_lr) <= 0 or args.alpha < 0:
        parser.error("Epoch counts and learning rates must be positive, alpha must be nonnegative")
    if args.imagenet and args.variant != "tiny":
        parser.error("--imagenet requires --variant tiny")
    if args.mode == "baseline" and (args.pretrained_generator or args.pretrain_only):
        parser.error("The baseline has no generator")
    for name in (args.category, args.defect):
        if not name or name == ".." or Path(name).name != name:
            parser.error("Use a single directory name for --category and --defect")
    if args.output is None:
        args.output = (
            Path("output")
            / args.category
            / ("pretrain" if args.pretrain_only else f"{args.defect}_p{args.partition}_{args.mode}")
        )
    return args


def prepare_generator(args, good, metadata, resume):
    generator = make_generator(args.variant).to(args.device)
    if resume:
        generator.load_state_dict(resume["generator"])
    elif args.pretrained_generator:
        state = read_checkpoint(args.pretrained_generator)
        if state["stage"] != "pretrain" or any(state[k] != v for k, v in metadata.items()):
            raise ValueError("Stage-1 checkpoint must match the category, resolution and variant")
        generator.load_state_dict(state["generator"])
    else:
        loader = DataLoader(
            MVtecDataset(good, args.image_size),
            batch_size=args.batch_size,
            num_workers=args.workers,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(generator.parameters(), lr=args.generator_lr)
        for epoch in range(1, args.pretrain_epochs + 1):
            loss = inpaint_epoch(generator, loader, optimizer, args.device)
            print(f"Pretrain {epoch}  -SSIM {loss:.6f}", flush=True)
        save_state(
            args.output / "generator.pth",
            stage="pretrain",
            **metadata,
            generator=generator.state_dict(),
        )
    generator.freeze_backbone()
    return generator


def fit_separately(args, generator, split):
    trainable = [p for p in generator.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.generator_lr)
    count = max(len(split.train_good), len(split.train_defect))
    paths = [split.train_defect[i % len(split.train_defect)] for i in range(2 * count)]
    positives = MVtecDataset(paths, args.image_size)
    loader = DataLoader(
        positives, batch_size=args.batch_size // 2, shuffle=True, num_workers=args.workers
    )
    for epoch in range(1, args.epochs + 1):
        loss = inpaint_epoch(generator, loader, optimizer, args.device, defect=True)
        print(f"Separate generator {epoch}  -SSIM {loss:.6f}", flush=True)


def run(args):
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"variant": args.variant, "image_size": args.image_size, "category": args.category}
    if args.pretrain_only:
        folder = args.root / args.category / "train" / "good"
        good = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not good:
            raise ValueError(f"No normal images in {folder}")
        prepare_generator(args, good, metadata, None)
        return

    split = make_split(args.root, args.category, args.defect, args.partition, args.seed)
    experiment = dict(
        **metadata,
        defect=args.defect,
        partition=args.partition,
        seed=args.seed,
        mode=args.mode,
        alpha=args.alpha,
        split=split.manifest(),
    )
    resume = read_checkpoint(args.resume) if args.resume else None
    if resume and (
        resume["stage"] != "train" or any(resume[k] != v for k, v in experiment.items())
    ):
        raise ValueError("Resume requires the same experiment and split as the training checkpoint")
    start = resume["epoch"] + 1 if resume else 1
    if start > args.epochs:
        raise ValueError("--epochs must exceed the number of completed epochs")
    settings = {
        key: getattr(args, key)
        for key in ("pretrain_epochs", "imagenet", "batch_size", "lr", "generator_lr", "workers")
    }
    settings["reuse_stage1"] = args.pretrained_generator is not None
    if resume:
        settings = resume["settings"]
        if settings["batch_size"] != args.batch_size:
            raise ValueError("Resume requires the same batch size")
    experiment["settings"] = settings
    (args.output / "split.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    generator = None
    if args.mode != "baseline":
        generator = prepare_generator(args, split.train_good, metadata, resume)
        if args.mode == "separate" and not resume:
            fit_separately(args, generator, split)

    # Use the same initial classifier across ablations, independent of pretraining.
    torch.manual_seed(args.seed)
    classifier = Classifier(args.variant, args.image_size, args.imagenet and not resume).to(
        args.device
    )
    joint = args.mode in ("joint", "mean")
    model = (
        REGNet(classifier, generator, attention=args.mode == "joint").to(args.device)
        if joint
        else classifier
    )
    groups = [{"params": classifier.parameters()}]
    if joint:
        groups.append(
            {
                "params": [p for p in generator.parameters() if p.requires_grad],
                "lr": args.generator_lr,
            }
        )
        if model.fusion is not None:
            groups.append({"params": model.fusion.parameters()})
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    if resume:
        classifier.load_state_dict(resume["classifier"])
        if args.mode == "joint":
            model.fusion.load_state_dict(resume["fusion"])
        optimizer.load_state_dict(resume["optimizer"])
        del resume

    for epoch in range(start, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        augment = args.mode == "separate" or (joint and epoch > 1)
        teacher = snapshot(generator) if augment else None
        pairs = TrainingPairs(split, args.image_size, masks=generator is not None, augment=augment)
        loader = DataLoader(
            pairs, batch_size=args.batch_size // 2, shuffle=True, num_workers=args.workers
        )
        losses = train_epoch(
            model, loader, optimizer, args.device, alpha=args.alpha, teacher=teacher
        )
        print(
            json.dumps(
                {"epoch": epoch, "synthetic_pairs": pairs.count if augment else 0, **losses}
            ),
            flush=True,
        )
        weights = {"classifier": classifier.state_dict()}
        if generator is not None:
            weights["generator"] = generator.state_dict()
        if args.mode == "joint":
            weights["fusion"] = model.fusion.state_dict()
        save_state(
            args.output / "checkpoint.pth",
            stage="train",
            epoch=epoch,
            **experiment,
            optimizer=optimizer.state_dict(),
            **weights,
        )

    save_state(
        args.output / "classifier.pth",
        stage="deploy",
        epoch=args.epochs,
        **experiment,
        classifier=classifier.state_dict(),
    )
    test = ImageDataset(split.test_good + split.test_defect, args.image_size)
    result = evaluate(classifier, DataLoader(test, batch_size=args.batch_size), args.device)
    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    run(arguments())
