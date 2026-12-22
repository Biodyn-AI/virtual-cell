import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class ReporterCorrespondenceTests(unittest.TestCase):
    def test_global_scale_recovers_proportional_finite_channels_and_rejects_missing_or_wrong_blank(self):
        from audit_myc_reporter_correspondence import discrepancies

        occupied = np.array([True, True, True, False, False])
        ref = np.array([100.0, 200.0, 300.0, 25.0, np.nan])
        raw = np.array(
            [[10.0, 20.0, 30.0, 2.5, 100.0], [10.0, 20.0, 30.0, 3.0, 0.0], [10.0, 0.0, 30.0, 2.5, 0.0]]
        )
        errors, scale = discrepancies(raw, ref, occupied)
        self.assertEqual(scale[0], 10.0)
        self.assertAlmostEqual(errors[0], 0.0)
        self.assertAlmostEqual(errors[1], 0.2)
        self.assertTrue(np.isinf(errors[2]))

    def test_closest_allowed_isotope_retains_true_monoisotopic_mass(self):
        from audit_myc_reporter_correspondence import compatible_precursors
        from extract_myc_raw_spectra import PROTON, ISOTOPE, peptide_mass

        neutral = peptide_mass("LISEEDLLR")
        match = compatible_precursors((neutral + ISOTOPE) / 3 + PROTON, 3, "LISEEDLLR")
        self.assertEqual(len(match), 1)
        self.assertEqual(match[0]["isotope"], 1)
        self.assertEqual(match[0]["neutral"], neutral)


if __name__ == "__main__":
    unittest.main()
