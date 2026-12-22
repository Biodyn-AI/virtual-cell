from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from review_reddy_erk_loading import protein_center


class LoadingTests(unittest.TestCase):
    def test_equal_peptide_and_protein_weight(self):
        rows={'P1':{'A':[[0.,1.]]*12,'B':[[0.,3.]]},'P2':{'C':[[0.,6.]]}}
        self.assertEqual(protein_center(rows),[0.,4.])
    def test_requires_positive_nonempty_reference_panel(self):
        with self.assertRaises(ValueError):
            protein_center({})
