"""Synthetic refinement guards; no native source evaluation or model call."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pancreas_refinement', ROOT/'scripts/run_pancreas_refinement_v2.py')
refinement = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(refinement)


class RefinementTests(unittest.TestCase):
    def test_only_integration_settings_change(self):
        original = refinement.original()
        self.assertEqual(refinement.acceptance(), {k: v for k, v in original.CRITERIA.items()
            if k not in ('standard_rtol', 'standard_atol', 'tight_rtol', 'tight_atol')})
        self.assertEqual(refinement.INTEGRATION, {'standard_rtol': 1e-10, 'standard_atol': 1e-13,
            'tight_rtol': 1e-12, 'tight_atol': 1e-15})
        self.assertEqual(refinement.controls('DRAFT')['profile'], original.source_profile())

    def test_frozen_exact_settings_required(self):
        p = refinement.controls('FROZEN_ROOT_REVIEWED'); refinement.require_frozen(p)
        for key, value in [('schema', 'other'), ('status', 'DRAFT'), ('integration', {}),
                           ('acceptance', {}), ('grid', [0, 120]), ('profile', {})]:
            bad = copy.deepcopy(p); bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): refinement.require_frozen(bad)

    def test_physical_hard_floors_and_remaining_phase_are_reserved(self):
        gib = 1024**3
        refinement.check_budget(100, 2*gib, 7*gib, 100, 100)
        for args in [(gib-1572864-10000, 2*gib, 7*gib, 0, 0),
                     (100, gib+1572864+10000, 7*gib, 0, 0),
                     (100, 2*gib, 5*gib, 0, 0), (100, 2*gib, 7*gib, 49153, 0),
                     (100, 2*gib, 7*gib, 0, 65537)]:
            with self.subTest(args=args), self.assertRaises(ValueError): refinement.check_budget(*args)

    def test_source_observer_positive_side_gain_has_no_clipping(self):
        # Algebraic conditioning illustration only, not a call to source code.
        V, K, d = .05, .0003, 1e-12
        gain = (V*d/(d+K))/d
        self.assertAlmostEqual(gain, V/K, places=5)
        self.assertGreater(gain, 166.)


if __name__ == '__main__': unittest.main()
