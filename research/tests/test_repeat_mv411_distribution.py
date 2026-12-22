import unittest
import numpy as np
from repeat_mv411_distribution import LEVELS, empirical, quantile_loss


class DistributionChecks(unittest.TestCase):
    def test_scaling_residuals_uses_only_training_samples(self):
        y = np.array([-2.0, 0.0, 4.0])
        center = np.zeros(3)
        scale = np.array([2.0, 1.0, 4.0])
        test = empirical(y, center, scale, np.array([5.0, -1.0]), np.array([3.0, 2.0]))
        expected = np.array(
            [
                5.0 + 3.0 * np.quantile([-1.0, 0.0, 1.0], LEVELS),
                -1.0 + 2.0 * np.quantile([-1.0, 0.0, 1.0], LEVELS),
            ]
        )
        np.testing.assert_array_equal(test, expected)

    def test_score_uses_every_quantile_and_rejects_crossing(self):
        y = np.array([0.0, 5.0])
        q = np.repeat(np.array([[0.0], [3.0]]), len(LEVELS), axis=1)
        np.testing.assert_allclose(quantile_loss(y, q), [0.0, 2.0])
        q[0, 2] = -1.0
        with self.assertRaises(ValueError):
            quantile_loss(y, q)
