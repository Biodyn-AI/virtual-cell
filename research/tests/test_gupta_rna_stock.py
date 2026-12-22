from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from score_gupta_rna_stock import guide_contrasts, validate_forecast


class DisputedFractionStudyTests(unittest.TestCase):
    def test_guide_backgrounds_have_separate_baselines_and_equal_weight(self):
        # NT1 doublets increase twofold; NT2 singletons decrease twofold.
        values = [10, 100, 20, 200, 20, 200, 20, 200, 40, 20, 20, 20]
        folds = guide_contrasts(values, [1]*12)
        self.assertEqual(folds["guide_balanced"], [0, 0, 0, 0])
        self.assertEqual(folds["NT1"], [0, 1, 1, 1])
        self.assertEqual(folds["NT2"], [0, -1, -1, -1])

    def test_missing_guide_reference_excludes_its_forecast_comparison(self):
        values = [0, 0, 20, 20, 20, 20, 20, 20, 2, 2, 2, 2]
        self.assertEqual(guide_contrasts(values,[1]*12)["guide_balanced"], [None]*4)

    def test_only_stock_is_eligible_for_a_polyadenylated_exonic_endpoint(self):
        document = dict(series="E-MTAB-9881",minutes=[0,30,90,180],reference="own T0",
                        dose_nM=3.12,withdrawal_h=48,
                        genes={"FOXO3":{"mature_fold":[1,1,2,1],"synthesis_fold":[1,8,8,8]}})
        self.assertEqual(validate_forecast(document,{"FOXO3"})["FOXO3"],[0,0,1,0])
