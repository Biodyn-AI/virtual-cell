import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_cycle_proxy import fit_marker


class CycleCalibrationTests(unittest.TestCase):
    def test_common_slope_and_study_specific_background(self):
        items=[('Gross',0,0.5),('Gross',1,2.5),('McLean',0,-0.2),('McLean',1,1.8)]
        fit=fit_marker(items)
        self.assertAlmostEqual(fit['slope'],2)
        self.assertAlmostEqual(fit['intercepts']['McLean'],-0.2)
        self.assertAlmostEqual(fit['marker_free_means']['Gross'],1.5)

    def test_unidentifiable_slope(self):
        with self.assertRaises(ValueError):
            fit_marker([('a',1,0),('b',2,0)])
