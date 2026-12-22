from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_class_i_erk_transmission import held_erk_rows


class HeldBlotTest(unittest.TestCase):
    def test_shared_vehicle_and_separate_drug_clocks(self):
        cells = {'A1': '23rd  experiment', 'A10': '24th  experiment', 'C2': 'p-MAPK'}
        for start, scale in [(3, 1.), (12, 10.)]:
            for offset, (key, value) in enumerate(zip(
                    ['D-0', 'A-0', 'B-0', 'D-1', 'A-1', 'B-1'], [2., 18., 1., 10., 14., 5.])):
                cells['A' + str(start + offset)] = key
                cells['C' + str(start + offset)] = scale * value
        rows = held_erk_rows(cells)
        self.assertEqual(rows['excess'], [.5, .5])
        self.assertEqual(rows['direct'], [.5, .5])
        cells['A8'] = 'A-1'
        with self.assertRaises(ValueError):
            held_erk_rows(cells)
