import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_myc_raw_spectra import (
    PROTON,
    REPORTER_MZ,
    peptide_mass,
    target_masses,
    mass_match,
    reporter_levels,
)
from score_myc_raw_spectra import isotope_share, competition, panel_identity


class MycRawSpectrumTests(unittest.TestCase):
    def test_fixed_tmt_labels_peptide_terminus_and_each_lysine(self):
        self.assertAlmostEqual(
            peptide_mass("GK"), 57.021464 + 128.094963 + 18.010565 + 2 * 304.207146, places=4
        )
        masses = target_masses(["SSDTEENVK"])
        self.assertTrue(
            mass_match((peptide_mass("SSDTEENVK") + 79.966331 + 1.003355) / 3 + PROTON, 3, masses)
        )
        self.assertFalse(mass_match(400.0, 3, masses))

    def test_reporter_peaks_do_not_cross_assign_neighbors(self):
        mz = [REPORTER_MZ["133N"], REPORTER_MZ["133C"]]
        signals = reporter_levels(mz, [12.0, 42.0])
        self.assertEqual(signals["133N"], 12)
        self.assertEqual(signals["133C"], 42)
        self.assertEqual(signals["131N"], 0)

    def test_isotope_assignment_uses_only_peaks_inside_actual_window(self):
        neutral = (500.0 - PROTON) * 2
        peaks = [[499.70, 5.0], [500.0, 50.0], [500.26, 20.0], [500.5016775, 30.0], [500.68, 2.0]]
        self.assertAlmostEqual(isotope_share(peaks, neutral, 2, 500.25, 0.35, 0.35), 0.8)
        self.assertIsNone(isotope_share([], neutral, 2, 500.25, 0.35, 0.35))

    def test_rectangular_flanks_distinguish_peak_outside_nominal_isolation(self):
        from score_myc_raw_spectra import flank_shares

        mono = 500.0
        obs = dict(
            isolation_center=mono, lower=0.35, upper=0.35, parent_peaks=[(499.57, 20.0), (500.0, 30.0)]
        )
        shares = flank_shares(obs, (mono - PROTON) * 2, 2)
        self.assertEqual(shares["0"]["10"], 1.0)
        self.assertEqual(shares["0.05"]["10"], 1.0)
        self.assertAlmostEqual(shares["0.1"]["10"], 0.6)

    def test_isoleucine_and_leucine_peptides_remain_mass_equivalent(self):
        self.assertEqual(panel_identity("THNVIER", {"THNVLER"}), "THNVLER")
        self.assertIsNone(panel_identity("THNVAER", {"THNVLER"}))

    def test_discordant_charge_tie_survives_third_row_until_a_better_score(self):
        from tempfile import TemporaryDirectory
        from score_myc_raw_spectra import read_comet

        with TemporaryDirectory() as tmp:
            table = Path(tmp) / "selected.txt"
            table.write_text(
                "scan\te-value\tplain_peptide\n1\t0.1\tAAA\n1\t0.1\tBBB\n1\t0.1\tBBB\n"
                "2\t0.1\tAAA\n2\t0.1\tBBB\n2\t0.01\tCCC\n"
            )
            rows = read_comet(table)
            self.assertTrue(rows[1].get("ambiguous"))
            self.assertFalse(rows[2].get("ambiguous"))
            self.assertEqual(rows[2]["plain_peptide"], "CCC")

    def test_decoy_competition_groups_ties(self):
        examples = [(0.001, False), (0.001, True), (0.002, False), (0.003, False)]
        values = competition(examples)
        self.assertAlmostEqual(values[0.001], 2.0 / 3)
        self.assertAlmostEqual(values[0.003], 2.0 / 3)


class PooledMycEvidenceTests(unittest.TestCase):
    def test_sequence_q_requires_unique_direction_and_collapses_charge_and_isoleucine(self):
        from score_myc_raw_spectra import sequence_competition

        records = [
            ("PEPTIDE", 0.0001, False),
            ("PEPTLDE", 0.0002, False),
            ("ALT", 0.01, False),
            ("ALT", 0.03, True),
            ("DEC", 0.02, True),
        ]
        winners, rates = sequence_competition(records)
        self.assertEqual(winners["PEPTLDE"], (0.0001, False))
        self.assertEqual(winners["ALT"], (0.01, True))
        self.assertEqual(winners["DEC"], (0.02, True))
        self.assertEqual(rates[0.0001], 1.0)

    def test_control_loading_estimate_weights_proteins_equally_and_uses_random_controls_only(self):
        from score_myc_raw_spectra import control_loading

        samples = [("A", "AAA", 1.0), ("A", "AAC", 1.0), ("A", "AAG", 1.0), ("B", "BBB", 2.0)]
        rows = [
            dict(
                peptide=seq,
                proteins=[protein],
                database_protein_count=1,
                control=True,
                MYC=False,
                peptide_q=0.001,
                raw_egf_pbs={"1h": value, "24h": value},
            )
            for protein, seq, value in samples
        ]
        rows.append(dict(rows[-1], proteins=["C"], control=False, raw_egf_pbs={"1h": 10.0, "24h": 10.0}))
        rows.append(dict(rows[-1], control=True, proteins=["C", "D"]))
        rows.append(dict(rows[-1], proteins=["sp|P01106|MYC_HUMAN"]))
        self.assertEqual(
            control_loading(rows)["24h"], {"proteins": 2, "peptides": 4, "spectra": 4, "median": 1.5}
        )

    def test_peptide_ratio_gives_equal_weight_to_each_unique_sequence(self):
        from score_myc_raw_spectra import pooled_summary

        rows = [
            dict(
                fraction=1,
                panel_sequence=g,
                peptide=g,
                raw_egf_pbs={"1h": 1.0, "24h": v},
                parent_isotope_share={"10": 1.0},
            )
            for g, v in [("A", 0.5), ("A", 0.7), ("A", 0.6), ("B", 1.4)]
        ]
        summary = pooled_summary(rows)
        self.assertAlmostEqual(summary["24h"]["median_spectrum_ratio"], 0.65)
        self.assertAlmostEqual(summary["24h"]["median_peptide_ratio"], 1.0)
        self.assertEqual(summary["24h"]["peptides"], 2)


class PreciselyConfiguredSearchTests(unittest.TestCase):
    def test_relocation_changes_only_database_name(self):
        from search_myc_raw_fraction import relocate_database

        template = "# hash frozen parameters\ndatabase_name = /prior/human.fasta\nnum_threads = 1\n"
        self.assertEqual(
            relocate_database(template, Path("/scratch/human.fasta")),
            template.replace("/prior/human.fasta", "/scratch/human.fasta"),
        )
        with self.assertRaises(ValueError):
            relocate_database(template + "database_name = other\n", Path("/scratch/human.fasta"))


if __name__ == "__main__":
    unittest.main()
