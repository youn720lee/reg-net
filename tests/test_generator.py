import unittest

import torch

from regnet.models.generator import InpaintingGenerator, _filter3x3


class TestGenerator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = InpaintingGenerator(width=4)
        self.image = torch.rand(2, 3, 33, 35)
        self.mask = torch.zeros_like(self.image[:, :1], dtype=torch.bool)
        self.mask[:, :, 7:20, 5:21] = True

    def test_pixelwise_kernels(self):
        image = torch.arange(12.0).view(1, 2, 2, 3)
        weights = torch.zeros(1, 9, 2, 3)
        weights[:, 4, 0] = 1  # Center on the first row
        weights[:, 5, 1] = 1  # Right neighbor on the second row
        expected = image.clone()
        expected[:, :, 1] = image[:, :, 1, [1, 2, 2]]
        torch.testing.assert_close(_filter3x3(image, weights), expected)

    @torch.no_grad()
    def test_missing_content_cannot_leak(self):
        rgb, features = self.model(self.image, self.mask)
        self.assertEqual(features.shape, (2, 96, 33, 35))
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())
        known = ~self.mask.expand_as(rgb)
        self.assertTrue(torch.equal(rgb[known], self.image[known]))
        changed = self.image.masked_fill(self.mask, 0.9)
        rgb2, features2 = self.model(changed, self.mask.float())
        torch.testing.assert_close(rgb2, rgb)
        torch.testing.assert_close(features2, features)

    def test_pretrain_updates_both_filter_heads(self):
        rgb, _ = self.model(self.image, self.mask, defect=False)
        (rgb - self.image).square().mean().backward()
        for layer in (self.model.semantic_kernel, self.model.image_kernel):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.adapters.parameters()))

    def test_defect_adaptation_and_bypass(self):
        self.model.freeze_backbone()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.assertEqual(set(params), set(self.model.adapters.parameters()))
        optimizer = torch.optim.Adam(params, lr=0.01)
        before, _ = self.model(self.image, self.mask, defect=False)
        flags = torch.tensor([False, True])
        generated, _ = self.model(self.image, self.mask, defect=flags)
        (generated - self.image).square().mean().backward()
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        optimizer.step()
        after, _ = self.model(self.image, self.mask, defect=False)
        mixed, _ = self.model(self.image, self.mask, defect=flags)
        enabled, _ = self.model(self.image, self.mask, defect=True)
        torch.testing.assert_close(after, before)
        torch.testing.assert_close(mixed[0], before[0])
        torch.testing.assert_close(mixed[1], enabled[1])
        self.assertFalse(torch.allclose(mixed[1], generated[1]))

    def test_bad_shapes(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            self.model(self.image, self.mask[:, 0])
        with self.assertRaisesRegex(ValueError, "defect"):
            self.model(self.image, self.mask, defect=torch.ones(3))


if __name__ == "__main__":
    unittest.main()
