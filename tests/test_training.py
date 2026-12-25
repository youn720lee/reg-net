"""Offline checks for the complete two-stage pipeline and inference path."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from regnet import build_model, generate, load_generator, predict
from regnet.api import read_checkpoint
from regnet.data import make_split
from regnet.engine import TrainingPairs, snapshot
from regnet.models import Classifier, REGNet, make_generator
from regnet.train import arguments, run


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_objective_gradients_and_inference_bypass(self):
        torch.manual_seed(13)
        generator = make_generator("smoke")
        generator.freeze_backbone()
        model = REGNet(Classifier("smoke", 64), generator)
        teacher = snapshot(generator)
        x = torch.rand(2, 3, 64, 64)
        mask = torch.zeros_like(x[:, :1])
        mask[:, :, 16:48, 16:48] = 1
        losses = model.joint_loss(x, mask, torch.tensor([0, 1]), 0.3)
        expected = losses["cls"] + losses["gen"] + 0.3 * losses["dr"]
        torch.testing.assert_close(losses["total"], expected)
        losses["total"].backward()
        for module in (
            model.fusion,
            model.classifier.encoder,
            model.classifier.head,
            generator.adapters,
        ):
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            )
        self.assertTrue(all(p.grad is None for p in generator.kernel.parameters()))
        self.assertFalse(teacher.training)
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        old = next(teacher.adapters.parameters()).clone()
        with torch.no_grad():
            next(generator.adapters.parameters()).add_(1)
        torch.testing.assert_close(next(teacher.adapters.parameters()), old)

        model.eval()
        with (
            patch.object(model.generator, "forward", side_effect=AssertionError),
            patch.object(model.fusion, "forward", side_effect=AssertionError),
        ):
            torch.testing.assert_close(model(x), model.classifier(x))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "run"
        for subdir, count in (("train/good", 3), ("test/good", 2), ("test/crack", 6)):
            folder = self.root / "hazelnut" / subdir
            folder.mkdir(parents=True)
            for i in range(count):
                image = Image.new("RGB", (32, 32), (50 + i, 110, 210))
                if subdir == "test/crack":
                    image.paste((20, 30, 40), (i, 5, i + 10, 20))
                image.save(folder / f"{i:03}.png")
        self.split = make_split(self.root, "hazelnut", "crack")
        masks = self.root / "hazelnut/ground_truth/crack"
        masks.mkdir(parents=True)
        # Deliberately provide no held-out masks.
        for path in self.split.train_defect:
            mask = Image.new("L", (32, 32))
            i = int(path.stem)
            mask.paste(255, (i, 5, i + 10, 20))
            mask.save(masks / f"{path.stem}_mask.png")
        self.mask = mask

    def train(self, *options):
        argv = [
            "train",
            "--root",
            str(self.root),
            "--output",
            str(self.out),
            "--variant",
            "smoke",
            "--device",
            "cpu",
            "--image-size",
            "32",
            "--pretrain-epochs",
            "1",
            "--batch-size",
            "4",
            "--epochs",
            "1",
            *map(str, options),
        ]
        with patch.object(sys, "argv", argv):
            run(arguments())

    def test_resume_deploy_generate(self):
        self.train("--pretrain-only")
        pretrain = self.out / "generator.pth"
        self.train("--pretrained-generator", pretrain)
        checkpoint = self.out / "checkpoint.pth"
        self.train("--resume", checkpoint, "--epochs", 2)
        state = read_checkpoint(checkpoint)
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(state["split"], self.split.manifest())
        self.assertEqual(json.loads((self.out / "results.json").read_text())["count"], 6)
        deploy = self.out / "classifier.pth"
        self.assertFalse({"fusion", "generator", "optimizer"} & read_checkpoint(deploy).keys())
        good = self.split.test_good[0]
        result = predict(build_model(deploy), good)
        self.assertEqual(result, predict(build_model(checkpoint), good))
        self.assertTrue(0 <= result["defect_probability"] <= 1)
        generator, size = load_generator(checkpoint)
        self.assertEqual(generate(generator, good, self.mask, image_size=size).size, (32, 32))
        with self.assertRaises(ValueError):
            self.train("--partition", 2, "--resume", checkpoint, "--epochs", 3)
        # Restart from stage 1 and compare the same two epochs without interruption.
        self.train("--pretrained-generator", pretrain, "--epochs", 2)
        for key, weight in read_checkpoint(checkpoint)["classifier"].items():
            torch.testing.assert_close(weight, state["classifier"][key])

    def test_ablation_branches(self):
        for mode in ("baseline", "separate", "mean"):
            with self.subTest(mode=mode):
                self.train("--mode", mode)
                state = read_checkpoint(self.out / "checkpoint.pth")
                self.assertEqual("generator" in state, mode != "baseline")
                self.assertNotIn("fusion", state)

    def test_augmented_pass_has_matched_budget(self):
        original = TrainingPairs(self.split, 32, masks=False, augment=False)
        augmented = TrainingPairs(self.split, 32, masks=True, augment=True)
        self.assertEqual(len(original), len(augmented))
        self.assertFalse(any(s["synthesize"] for s in original))
        self.assertEqual(sum(s["synthesize"] for s in augmented), len(self.split.train_good))


if __name__ == "__main__":
    unittest.main()
