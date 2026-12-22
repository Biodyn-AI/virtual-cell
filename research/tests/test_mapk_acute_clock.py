from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from forecast_mapk_acute_clock import reaction_ids, reset_cycle


class CycleKineticsTests(unittest.TestCase):
    def test_enrolled_feedback_and_expression_bounds(self):
        chosen = reaction_ids()
        self.assertTrue({'vP1','vP33','vP38','vP74','vP177'} <= chosen)
        self.assertFalse(chosen & {'vP11','vP12','vP42','vP46','vP50','vP56','vP62','vP70','vP90','vP137','vRP30_1','vTL1'})

    def test_reset_each_application_to_authentic_rates(self):
        rr = {'k2': 2., 'k3': 3., 'off':0., 'unrelated': 4.}
        audited = {'vP1': ('k2',2.), 'vP2': ('k3',3.), 'vP75': ('off',0.)}
        reset_cycle(rr,audited,4.)
        reset_cycle(rr,audited,2.)
        self.assertEqual(rr, {'k2':4., 'k3':6., 'off':0., 'unrelated':4.})
        with self.assertRaises(ValueError):
            reset_cycle(rr,audited,0.)
