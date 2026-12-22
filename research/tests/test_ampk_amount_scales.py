"""Algebraic unit checks only; no model/source-function evaluation."""
import importlib.util
from fractions import Fraction
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('amount_scales', ROOT/'scripts/audit_ampk_amount_scales_v1.py')


class AmountScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(cls.module)

    def test_binding_connects_all_participants_but_not_unrelated_pool(self):
        columns = {'bind': {'AMP': -1, 'AMPK': -1, 'complex': 1},
                   'report': {'R': -1, 'pR': 1}}
        self.assertEqual(self.module.components(columns),
                         [['AMP', 'AMPK', 'complex'], ['R', 'pR']])

    def test_ak_coefficient_two_cancels_in_extent_scale(self):
        column = {'AMP': -1, 'ATP': -1, 'ADP': 2}
        self.assertEqual(self.module.extent_scale(column, {n: Fraction(7, 3) for n in column}), Fraction(7, 3))
        # This unequal scale preserves total adenylate for AK alone, but does
        # not preserve its literal one-extent 1:1:2 molecular stoichiometry.
        scales = {'AMP': 2, 'ATP': 1, 'ADP': Fraction(3, 2)}
        self.assertEqual(sum(column[n]*scales[n] for n in column), 0)
        with self.assertRaises(ValueError):
            self.module.extent_scale(column, scales)

    def test_mixed_scale_counterexample_despite_numeric_inventory(self):
        column = {'AMP': -1, 'AMPK': -1, 'complex': 1}
        self.assertEqual(column['AMP'] + column['complex'], 0)
        self.assertEqual(1000*column['AMP'] + column['complex'], -999)
        with self.assertRaises(ValueError):
            self.module.extent_scale(column, {'AMP': 1000, 'AMPK': 1, 'complex': 1})

    def test_equal_amount_scale_does_not_require_equal_volumes(self):
        column = {'free': -1, 'bound': 1}
        self.assertEqual(self.module.extent_scale(column, {'free': 1000*1, 'bound': 1*1000}), 1000)

    def test_nonpositive_or_noninteger_stoichiometry_rejected(self):
        with self.assertRaises(ValueError):
            self.module.extent_scale({'A': -1, 'B': 1}, {'A': 0, 'B': 0})
        with self.assertRaises(ValueError):
            self.module.components({'bad': {'A': -0.5, 'B': 1}})


if __name__ == '__main__':
    unittest.main()
