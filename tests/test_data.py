import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch.utils.data import DataLoader

from regnet.data import ImageDataset, MVtecDataset, load_image, load_mask, make_split


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "hazelnut"
        for subdir, count in (
            ("train/good", 3),
            ("test/good", 2),
            ("test/crack", 11),
            ("test/hole", 2),
        ):
            folder = self.base / subdir
            folder.mkdir(parents=True)
            for i in range(count):
                Image.new("RGB", (40, 32), (255, i, 0)).save(folder / f"{i:03}.png")

    def test_partitions_can_be_replayed_without_global_random_state(self):
        (self.base / "test/crack/notes.txt").write_text("ignored")
        state = random.getstate()
        manifests = set()
        for p in range(1, 6):
            split = make_split(self.root, "hazelnut", "crack", partition=p)
            self.assertEqual(len(split.train_good), 3)
            self.assertEqual(len(split.test_good), 2)
            self.assertEqual(len(split.train_defect), 3)
            self.assertEqual(len(split.test_defect), 8)
            self.assertTrue(all(f.is_absolute() for f in split.train_defect))
            train = set(split.train_good + split.train_defect)
            test = set(split.test_good + split.test_defect)
            self.assertTrue(train.isdisjoint(test))
            manifest = split.manifest()
            self.assertEqual(manifest, make_split(self.root, "hazelnut", "crack", p).manifest())
            self.assertEqual(manifest["train_good"][0], "hazelnut/train/good/000.png")
            self.assertTrue(
                all(s.startswith("hazelnut/test/crack/") for s in manifest["train_defect"])
            )
            manifests.add(json.dumps(manifest))
        self.assertGreater(len(manifests), 1)
        self.assertEqual(state, random.getstate())

    def test_small_classes_and_invalid_requests(self):
        split = make_split(self.root, "hazelnut", "hole")
        self.assertEqual(len(split.train_defect), 1)
        self.assertEqual(len(split.test_defect), 1)
        split.train_defect[0].unlink()
        for defect, partition in (("hole", 1), ("crack", 6), ("good", 1), ("../crack", 1)):
            with self.assertRaises(ValueError):
                make_split(self.root, "hazelnut", defect, partition)

    def test_evaluation_never_needs_ground_truth_or_rng(self):
        split = make_split(self.root, "hazelnut", "crack")
        dataset = ImageDataset([split.test_good[0], split.test_defect[0]], image_size=16)
        rng = torch.get_rng_state()
        self.assertEqual(dataset[0]["label"], 0)
        self.assertEqual(dataset[1]["label"], 1)
        self.assertNotIn("mask", dataset[1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_training_masks_and_collation(self):
        split = make_split(self.root, "hazelnut", "crack")
        defect = split.train_defect[0]
        dataset = MVtecDataset([split.train_good[0], defect], image_size=8)
        with self.assertRaises(FileNotFoundError):
            dataset[1]
        path = self.base / "ground_truth" / "crack" / f"{defect.stem}_mask.png"
        path.parent.mkdir(parents=True)
        mask = Image.new("L", (40, 32))
        mask.save(path)
        with self.assertRaisesRegex(ValueError, "Empty defect mask"):
            dataset[1]
        mask.putpixel((0, 0), 255)
        mask.putpixel((39, 31), 1)
        mask.save(path)
        batch = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(batch["label"].tolist(), [0, 1])
        self.assertEqual(batch["path"][1], str(defect))
        self.assertEqual(batch["image"].shape, (2, 3, 8, 8))
        self.assertEqual(batch["mask"].shape, (2, 1, 8, 8))
        self.assertTrue(torch.all(batch["image"][:, 0] == 1))
        self.assertTrue(torch.all(batch["image"][:, 2] == 0))
        self.assertTrue(1 <= batch["mask"][0].sum() <= 16)
        self.assertEqual(batch["mask"][1].sum(), 2)
        torch.testing.assert_close(batch["mask"][1], load_mask(mask, 8))

    def test_pil_input_and_random_hole_replay(self):
        image = Image.new("L", (64, 40), 128)
        tensor = load_image(image)
        self.assertEqual(tensor.shape, (3, 256, 256))
        torch.testing.assert_close(tensor, torch.full_like(tensor, 128 / 255))
        data = MVtecDataset([self.base / "train/good/000.png"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            first = data[0]["mask"]
            torch.manual_seed(5)
            self.assertTrue(torch.equal(first, data[0]["mask"]))
            self.assertFalse(torch.equal(first, data[0]["mask"]))


if __name__ == "__main__":
    unittest.main()
