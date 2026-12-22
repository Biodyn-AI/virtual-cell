from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from score_nuclear_rna_challenge import observed_contrast, forecast_log, score_group


class NuclearChallengeTests(unittest.TestCase):
    def test_untreated_reference_is_taken_at_same_elapsed_time(self):
        self.assertEqual(observed_contrast([10, 20, 20, 40, 30, 60], [1, 1, 2, 2, 3, 3]), 1.)
        self.assertIsNone(observed_contrast([0, 20, 0, 20, 0, 20], [1]*6))

    def test_paired_challenge_rejects_own_baseline(self):
        document = dict(series="E-MTAB-5370", minutes=[0, 30], reference="own T0",
                        dose_nM=3.12, withdrawal_h=48, genes={"A": {"mature_fold": [1, 2]}})
        with self.assertRaises(ValueError):
            forecast_log(document, {"A"})
        document["reference"] = "time-matched vehicle"
        self.assertEqual(forecast_log(document, {"A"}), {"A": 1})

    def test_gene_weighting_preserves_ties(self):
        summary = score_group({"A": 1, "B": -2}, {"arm": {"A": 0.5, "B": 0}}, ["A", "B"])
        self.assertEqual(summary["arm"]["mae"], 1.25)
        self.assertEqual(summary["arm"]["gain_vs_constant"], 0.25)
        self.assertEqual(summary["arm"]["won"], 1)
        self.assertEqual(summary["arm"]["tied"], 1)
