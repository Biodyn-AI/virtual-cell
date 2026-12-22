from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from simulate_mcf10a_pi3k_response import enrolled_drugs, validate_sampling


class Pi3kResponseTest(unittest.TestCase):
    def test_drug_activity_is_calibrated_separately_and_vehicle_is_first(self):
        arms = enrolled_drugs(['alpelisib', 'A66'])
        self.assertEqual(list(arms), ['vehicle', 'alpelisib', 'A66'])
        self.assertAlmostEqual(arms['alpelisib']['fraction'], .3004809984)
        self.assertAlmostEqual(arms['A66']['fraction'], .3572258165)
        self.assertEqual(arms['vehicle']['fraction'], 1.)
        for labels in ([], ['alpelisib', 'alpelisib'], ['A66', 'unknown']):
            with self.assertRaises(ValueError):
                enrolled_drugs(labels)

    def test_clock_range_and_treatment_start(self):
        validate_sampling([0., 1., 300.])
        for clocks in ([0.], [1., 300.], [0., 2., 1.], [0., float('nan')], [0., 1441.]):
            with self.assertRaises(ValueError):
                validate_sampling(clocks)
