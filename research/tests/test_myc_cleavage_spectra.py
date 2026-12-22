import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class CleavagePanelTests(unittest.TestCase):
    def test_enumeration_distinguishes_crossing_from_ending_and_excludes_known_sequences(self):
        from myc_cleavage_panel import eligible_peptides

        sequence = "AAAAAAKGGGGGGKRTTTTTTK"
        panel = eligible_peptides(sequence, 14, {"GGGGGGK"})
        by_sequence = {entry["sequence"]: entry for entry in panel}
        self.assertNotIn("GGGGGGK", by_sequence)
        self.assertEqual(by_sequence["AAAAAAK"]["region"], "upstream")
        self.assertEqual(by_sequence["AAAAAAKGGGGGGK"]["region"], "cleavage_ending")
        self.assertEqual(by_sequence["GGGGGGKRTTTTTTK"]["region"], "cleavage_spanning")
        self.assertNotIn("RTTTTTTK", by_sequence)

    def test_junction_requires_a_crossing_fragment_and_a_distinct_boundary_fragment(self):
        from myc_cleavage_panel import inspect_junction
        from extract_myc_raw_spectra import RESIDUES, PROTON

        # The y2 ion includes tagged K313 and R314. y1 begins at R314.
        y1 = RESIDUES["R"] + 18.010565 + PROTON
        y2 = RESIDUES["K"] + 304.207146 + y1
        single = inspect_junction("AAAAAAKR", 307, 313, 2, "", [(y2, 100.0)])
        both = inspect_junction("AAAAAAKR", 307, 313, 2, "", [(y1, 10.0), (y2, 100.0)])
        self.assertFalse(single["junction_supported"])
        self.assertTrue(both["junction_supported"])
        self.assertIn("y2+1", both["crossing_ions"])
        self.assertIn("y1+1", both["boundary_ions"])

    def test_lysine_before_proline_is_not_a_tryptic_boundary(self):
        from myc_cleavage_panel import eligible_peptides

        entries = eligible_peptides("AAGGGGKPLVLKRTTTTTTK", 12, set())
        self.assertNotIn("AAGGGGK", {entry["sequence"] for entry in entries})
        self.assertIn("AAGGGGKPLVLK", {entry["sequence"] for entry in entries})


if __name__ == "__main__":
    unittest.main()
