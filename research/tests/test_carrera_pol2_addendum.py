from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_carrera_pol2_addendum import score_gene


class SecondaryComparatorTests(unittest.TestCase):
    def test_same_reference_as_the_registered_stock_comparison(self):
        row={"tpm":[10,10,20,20,20,20,20,20,40,80,80,80],
             "estimated_counts":[20,20,40,40,40,40,40,40,80,160,160,160],"eligible":True}
        score=score_gene(row,{"primary":{"size_factors":[1]*12}},[0,1,1,1])
        self.assertEqual(score["primary"]["guide_balanced"]["across_post_EGF"]["mae"],0)
        self.assertEqual(score["primary"]["guide_balanced"]["across_post_EGF"]["gain_vs_constant"],1)

    def test_excluded_target_remains_excluded(self):
        row={"tpm":[1]*12,"estimated_counts":[1]*12,"eligible":False}
        report=score_gene(row,{"primary":{"size_factors":[1]*12}},[0,0,0,0])
        self.assertEqual(report["primary"]["guide_balanced"]["across_post_EGF"]["n"],0)
