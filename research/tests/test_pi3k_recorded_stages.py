from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from review_pi3k_finite_response import check_stage_start


class StageTest(unittest.TestCase):
    def test_preserves_all_28_resources_and_resets_only_nine_integrals(self):
        previous = [i * 3e-7 for i in range(28)] + [2e-18] * 9
        expected = previous[:28] + [0.] * 9
        check_stage_start(previous, expected)
        for i in (0, 18, 27, 28, 36):
            changed = expected.copy()
            changed[i] += 1e-15
            with self.assertRaises(ValueError):
                check_stage_start(previous, changed)
