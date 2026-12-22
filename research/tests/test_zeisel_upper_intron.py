import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from zeisel_intron_aggregation_sensitivity import upper_fc


class UpperIntronSummaryTests(unittest.TestCase):
    def test_fewer_than_ten_probe_sets_use_the_maximum_fold(self):
        self.assertEqual(upper_fc([-1,0,1,2]), 2.)

    def test_ninety_percentile_interpolates_on_the_linear_fold_scale(self):
        self.assertAlmostEqual(upper_fc([0.]*9+[math.log2(11)]),1.)
