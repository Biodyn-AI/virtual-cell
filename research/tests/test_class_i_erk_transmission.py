from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_class_i_erk_transmission import effective_residual, transfer_exponent


class TransferTests(unittest.TestCase):
    def test_recovers_donor_and_preserves_vehicle(self):
        exponent = transfer_exponent(.25, .5)
        self.assertAlmostEqual(exponent, .5)
        self.assertAlmostEqual(effective_residual(.25, exponent), .5)
        self.assertAlmostEqual(effective_residual(.09, exponent), .3)
        self.assertEqual(effective_residual(1., exponent), 1.)

    def test_endpoints_and_out_of_domain(self):
        self.assertEqual(effective_residual(.3, transfer_exponent(.25, 0.)), 0.)
        self.assertEqual(effective_residual(1., transfer_exponent(.25, 0.)), 1.)
        self.assertEqual(effective_residual(0., transfer_exponent(.25, 1.)), 1.)
        for anchor, measured in [(1., .5), (0., .5), (-1., .5), (.25, 1.1)]:
            with self.assertRaises(ValueError):
                transfer_exponent(anchor, measured)
        for activity, exponent in [(-.5, 0.), (1., -.5), (.2, float('nan'))]:
            with self.assertRaises(ValueError):
                effective_residual(activity, exponent)
