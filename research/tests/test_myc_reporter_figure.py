import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class MycReporterFigureTests(unittest.TestCase):
    def test_source_linked_spectrum_is_displayed_once_and_requires_a_compatible_precursor(self):
        from plot_myc_reporter_evidence import measurements

        sample = dict(
            fraction=3,
            scan=10,
            peptide_q=0.005,
            panel_sequence="AAA",
            raw_egf_pbs={"1h": 1.1, "24h": 0.8},
            parent_share_by_extra_window_mz={"0": {"10": 1.0}, "0.1": {"10": 0.6}},
        )
        obs = dict(
            fraction=3,
            scan=10,
            mass_compatible=True,
            raw_reporters={"128N": 1.1, "126": 1.0, "133C": 0.8, "131N": 1.0},
            precursor_hypotheses=[{"conditional_flank_shares": {"0": {"10": 1.0}, "0.1": {"10": 0.6}}}],
        )
        rows = measurements(
            {"MYC": [sample]},
            {
                "peptides": {
                    "AAA": {"matching_spectra": [obs, dict(obs, scan=12, mass_compatible=False)]},
                    "BBB": {"matching_spectra": [dict(obs, scan=11)]},
                }
            },
        )
        self.assertEqual(
            [(r["sequence"], r["kind"]) for r in rows], [("AAA", "independent"), ("BBB", "source")]
        )
        self.assertEqual(rows[0]["flank_share"], 0.6)

    def test_registered_correction_can_show_a_source_link_without_claiming_independent_sequence(self):
        from plot_myc_reporter_evidence import measurements

        seq = "SESGSPSAGGHSKPPHSPLVLK"
        source = dict(
            fraction=22,
            scan=34238,
            mass_compatible=False,
            precursor_hypotheses=[],
            raw_reporters={"128N": 1.12, "126": 1.0, "133C": 1.1, "131N": 1.0},
        )
        hypothesis = dict(
            fraction=22,
            scan=34238,
            winner="OTHER",
            proteins=["POTHER"],
            spectrum_q=0.9,
            peptide_q=0.8,
            matched_ions=5,
            conditional_share={"0": {"10": 1.0}, "0.1": {"10": 0.88}},
        )
        evidence = {"peptides": {seq: {"matching_spectra": [source]}}}
        rows = measurements({"MYC": []}, evidence, {"named_source_acquisition": hypothesis})
        self.assertEqual(
            (rows[0]["kind"], rows[0]["flank_share"], rows[0]["fold"]["24h"]), ("source", 0.88, 1.1)
        )
        hypothesis.update(winner=seq, proteins=["sp|P01106|MYC_HUMAN"], spectrum_q=0.003, peptide_q=0.004)
        qualified = measurements({"MYC": []}, evidence, {"named_source_acquisition": hypothesis})
        self.assertEqual(qualified[0]["kind"], "corrected")


if __name__ == "__main__":
    unittest.main()


def test_full_acquisition_rows_plot_once_on_true_map_and_keep_conditional_status():
    from plot_myc_reporter_evidence import measurements
    row = dict(fraction=23, scan=20, sequence="TEST", shift=0, qualified_named_MYC=False,
               raw_reporters={"128N": 4, "126": 2, "133C": 1, "131N": 2}, conditional_source_isotope_share=None)
    original = dict(observations=[row, dict(row, shift=1)])
    corrected = dict(observations=[dict(row, qualified_named_MYC=True), dict(row, shift=1)])
    additional = {"settings": {"registered": original, "negative_isotope": corrected}}
    result = measurements({"MYC": []}, {"peptides": {}}, additional_audit=additional)
    assert len(result) == 1 and result[0]["kind"] == "corrected"
    assert result[0]["fold"] == {"1h": 2, "24h": .5} and result[0]["flank_share"] is None
    corrected["observations"][0]["qualified_named_MYC"] = False
    assert measurements({"MYC": []}, {"peptides": {}}, additional_audit=additional)[0]["kind"] == "source"


def test_confirmed_modified_sequence_uses_its_calculated_mass_for_the_plot_share():
    from plot_myc_reporter_evidence import measurements
    row = dict(fraction=23, scan=20, sequence="TEST", shift=0, qualified_named_MYC=False,
               raw_reporters={"128N": 4, "126": 2, "133C": 1, "131N": 2},
               conditional_source_isotope_share={"0": {"10": 0.0}, "0.1": {"10": 0.0}})
    winner = dict(row, qualified_named_MYC=True, winner_parent_share={"0": {"10": .8}, "0.1": {"10": .7}})
    additional = {"settings": {"registered": {"observations": [row]}, "negative_isotope": {"observations": [winner]}}}
    measurement = measurements({"MYC": []}, {"peptides": {}}, additional_audit=additional)[0]
    assert measurement["nominal_share"] == .8 and measurement["flank_share"] == .7
