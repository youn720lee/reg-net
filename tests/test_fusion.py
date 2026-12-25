import unittest

import torch

from regnet.models.fusion import AttentionFusion


class AttentionFusionTests(unittest.TestCase):
    def test_default_width_and_convex_gate(self):
        fusion = AttentionFusion()
        fg = torch.randn(2, 96, 5, 7)
        fcls = torch.randn_like(fg)
        with torch.no_grad():
            fused = fusion(fg, fcls)
            self.assertEqual(fused.shape, fg.shape)
            self.assertTrue((fused >= torch.minimum(fg, fcls) - 1e-6).all())
            self.assertTrue((fused <= torch.maximum(fg, fcls) + 1e-6).all())
            torch.testing.assert_close(fusion(fg, fg), fg)

    def test_neutral_attention_averages_inputs(self):
        fusion = AttentionFusion(channels=8)
        fg = torch.randn(2, 8, 3, 5)
        fcls = torch.randn_like(fg)
        with torch.no_grad():
            for parameter in fusion.parameters():
                parameter.zero_()
            torch.testing.assert_close(fusion(fg, fcls), (fg + fcls) / 2)

    def test_independent_images_and_gradients(self):
        fusion = AttentionFusion(channels=16)
        fg = torch.randn(2, 16, 4, 7, requires_grad=True)
        fcls = torch.randn_like(fg, requires_grad=True)
        fused = fusion(fg, fcls)
        with torch.no_grad():
            torch.testing.assert_close(fused[:1], fusion(fg[:1], fcls[:1]))
        fused.square().mean().backward()
        for tensor in (fg, fcls, *fusion.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertGreater(fg.grad.abs().sum().item(), 0)
        self.assertGreater(fcls.grad.abs().sum().item(), 0)

    def test_reject_misaligned_maps(self):
        fusion = AttentionFusion(channels=8)
        good = torch.ones(1, 8, 3, 5)
        with self.assertRaises(ValueError):
            fusion(good, good.transpose(2, 3))
        with self.assertRaises(ValueError):
            fusion(good[:, :4], good[:, :4])
