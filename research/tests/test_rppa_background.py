import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_rppa_background import fit_background, evaluate


class BackgroundTests(unittest.TestCase):
    def test_offset_identification_and_perturbation(self):
        fitted = fit_background(9., 1., 2.)
        self.assertAlmostEqual(fitted["B_nM_equivalent"], 7.)
        low, high = fitted["B_under_one_percent_ratio_change"]
        self.assertLess(low, 7.)
        self.assertGreater(high, 7.)
        for ratio in (1., 1.001, 10., float("nan")):
            with self.assertRaises(ValueError):
                fit_background(9., 1., ratio)

    def test_time_alignment_and_held_scores(self):
        treated = [9., 5., 1., 1., 1.]
        control = [1.]*5
        # log2 measurements, containing the same constant 7 nM offset.
        import math
        signals = [[math.log2(c+7) for c in arm] for arm in (treated,control)]
        out = evaluate(treated,control,*signals,7.,transfer=False,native_floor=0.)
        self.assertEqual(out["paired"]["hours"],[4,8,24,48])
        self.assertAlmostEqual(out["paired"]["mae_log2"]["offset"],0.)
        self.assertEqual(out["HGF_or_EGF_shape"]["hours"],[4,8,24,48])
        self.assertAlmostEqual(out["PBS_shape"]["mae_log2"]["previous_measurement"],0.)
        out = evaluate(treated,control,*signals,7.,transfer=True,native_floor=1.)
        self.assertEqual(out["paired"]["hours"],[1,4,8,24,48])
        self.assertEqual(out["paired"]["previous_measurement_fold"][0],1.)
        self.assertIsNone(out["paired"]["mae_log2"]["no_background"])
