import pathlib
import sys
import unittest

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from score_flat90_amit import aggregate_probes


class AmitScores(unittest.TestCase):
    def test_exclude_undefined_curve_without_discarding_gene(self):
        values={'p':[2.,4.],'q':[1.,.5],'z':[0.,3.]}
        curve,used=aggregate_probes(['p','q','z','missing'],values,2)
        self.assertEqual(used,['p','q'])
        self.assertEqual(curve,[0.,0.])
        self.assertEqual(aggregate_probes(['z','missing'],values,2),([None,None],[]))
