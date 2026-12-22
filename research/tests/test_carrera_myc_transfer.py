from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_carrera_myc_rna import compare


class CarreraMycTests(unittest.TestCase):
    def test_separately_scores_the_equal_guide_curve_and_three_hour_endpoint(self):
        # The guides have different baseline abundances, but share an exact twofold pulse at 90 min.
        values = [2,4,2,4,4,8,2,4,20,20,40,20]
        forecast = {"model":[0,0,1,1], "constant":[0,0,0,0]}
        comparison = compare(values,[1]*12,forecast,True)
        primary = comparison["guide_balanced"]
        self.assertEqual(primary["observed_log2"],[0,0,1,0])
        self.assertAlmostEqual(primary["across_30_90_180"]["model"]["mae"],1/3)
        self.assertEqual(primary["at_180"]["model"]["mae"],1)
        self.assertEqual(primary["at_180"]["constant"]["mae"],0)

    def test_ineligible_counts_leave_observations_but_suppress_accuracy_claims(self):
        report = compare([1]*12,[1]*12,{"constant":[0]*4},False)
        self.assertIsNone(report["guide_balanced"]["across_30_90_180"]["constant"]["mae"])
