import math
import unittest

import torch

from regnet.models.criterion import defect_guided_loss, negative_ssim


class CriterionTests(unittest.TestCase):
    def test_negative_ssim_uses_unit_range(self):
        x = torch.rand(2, 3, 15, 11)
        self.assertAlmostEqual(negative_ssim(x, x).item(), -1.0, places=6)
        black = torch.zeros_like(x)
        white = torch.ones_like(x)
        expected = -(0.01**2) / (1 + 0.01**2)
        self.assertAlmostEqual(negative_ssim(black, white).item(), expected, places=6)

    def test_masked_ssim_excludes_unchanged_background(self):
        x = torch.zeros(2, 3, 32, 32)
        y = x.clone()
        y[:, :, 12:20, 12:20] = 1
        mask = y[:, :1]
        self.assertGreater(negative_ssim(x, y, mask), negative_ssim(x, y))
        torch.testing.assert_close(negative_ssim(x, y, torch.ones_like(mask)), negative_ssim(x, y))
        with self.assertRaises(ValueError):
            negative_ssim(x, y, mask * 0)

    def test_negative_ssim_uses_local_covariance(self):
        x = torch.arange(13 * 17).remainder(2).reshape(1, 1, 13, 17).float()
        self.assertGreater(negative_ssim(x, 1 - x).item(), 0.5)

    def test_dr_direction_reduction_and_pooling(self):
        # Averaging log-features over the two pixels gives p = (0.8, 0.2).
        fg = torch.tensor([[[[0.0, math.log(16.0)]], [[0.0, 0.0]]]])
        fcls = torch.zeros_like(fg)
        loss = defect_guided_loss(fg.repeat(3, 1, 1, 1), fcls.repeat(3, 1, 1, 1))
        expected = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        self.assertAlmostEqual(defect_guided_loss(fg, fg).item(), 0.0, places=6)

    def test_stability_and_gradients(self):
        for fn in (defect_guided_loss, negative_ssim):
            x = torch.rand(2, 3, 8, 7, dtype=torch.float16, requires_grad=True)
            y = torch.rand_like(x, requires_grad=True)
            loss = fn(x, y)
            self.assertEqual(loss.dtype, torch.float32)
            loss.backward()
            for tensor in (x, y):
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(tensor.grad.abs().sum().item(), 0)
        extreme = torch.tensor([1000.0, -1000.0]).reshape(1, 2, 1, 1)
        self.assertAlmostEqual(defect_guided_loss(extreme, -extreme).item(), 2000.0)

    def test_reject_broadcasting(self):
        x = torch.rand(2, 3, 11, 11)
        for fn in (defect_guided_loss, negative_ssim):
            with self.assertRaises(ValueError):
                fn(x, x[:1])
