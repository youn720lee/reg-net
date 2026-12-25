import json
import unittest
from unittest.mock import patch

import torch

from regnet.metrics import clustered_lpips, generation_metrics, polynomial_kid


class GenerationMetricTests(unittest.TestCase):
    def test_kid_uses_unbiased_within_terms_and_raw_scale(self):
        features = torch.tensor([[0.0], [1.0]])
        # Diagonals (1, 8) contribute only to the cross term.
        self.assertAlmostEqual(polynomial_kid(features, features), -3.5)
        self.assertAlmostEqual(polynomial_kid(torch.zeros(2, 2), torch.ones(3, 2)), 7.0)
        with self.assertRaises(ValueError):
            polynomial_kid(features[:1], features)

    def test_cluster_means_have_equal_weight(self):
        real = torch.tensor([0.0, 10.0, 20.0])
        generated = torch.tensor([1.0, 2.0, 6.0, 7.0, 9.0, 21.0])
        sizes = []

        def distance(a, b):
            sizes.append(len(a))
            return (a - b).abs()

        result = clustered_lpips(real, generated, distance, batch_size=2)
        # The first cluster has mean 1, the second 2 and the singleton is skipped.
        self.assertEqual(result, (1.5, 2))
        self.assertLessEqual(max(sizes), 2)
        self.assertEqual(sum(sizes), 3 * 6 + 1 + 3)

    def test_no_valid_cluster(self):
        x = torch.tensor([0.0, 1.0, 2.0])
        self.assertEqual(clustered_lpips(x, x, lambda a, b: (a - b).abs()), (None, 0))

    @patch("regnet.metrics._load_metrics")
    def test_offline_metric_pipeline(self, loader):
        def inception(images):
            self.assertEqual(images.dtype, torch.uint8)
            self.assertLessEqual(len(images), 2)
            return (images.float().mean((2, 3)) / 255,)

        def alex(a, b):
            self.assertTrue((-1 <= a).all() and (a <= 1).all())
            return (a - b).abs().mean((1, 2, 3), keepdim=True)

        loader.return_value = (inception, alex)
        real = torch.tensor([0.0, 1.0])[:, None, None, None].expand(-1, 3, 8, 8)
        generated = torch.cat((real, torch.full_like(real[:1], 0.25)))
        result = generation_metrics(real, generated, batch_size=2)
        self.assertEqual(result["real_count"], 2)
        self.assertEqual(result["generated_count"], 3)
        self.assertEqual(result["valid_clusters"], 1)
        self.assertAlmostEqual(result["clustered_lpips"], 0.5)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    @patch("regnet.metrics._load_metrics")
    def test_bad_inputs_rejected_before_loading_weights(self, loader):
        images = torch.zeros(2, 3, 8, 8)
        for invalid in (images[:1], images + 2, images + float("nan"), images[:, :1]):
            with self.assertRaises(ValueError):
                generation_metrics(images, invalid)
        loader.assert_not_called()
