from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from zeisel_precursor import constitutive_intron, summarize, exon_curve


class IntronicEvidenceTests(unittest.TestCase):
    def test_excludes_alternative_exon_and_other_gene_on_either_strand(self):
        main = ("A", "+", 0, 100, ((0, 10), (90, 100)))
        short = ("A", "+", 15, 80, ((15, 25), (70, 80)))
        antisense = ("B", "-", 40, 60, ((40, 43), (58, 60)))
        self.assertTrue(constitutive_intron((10, 15), "+", {"A"}, [main, short]))
        self.assertFalse(constitutive_intron((19, 26), "+", {"A"}, [main, short]))
        self.assertFalse(constitutive_intron((43, 45), "+", {"A"}, [main, antisense]))
        self.assertFalse(constitutive_intron((95, 105), "+", {"A"}, [main]))

    def test_triplicate_means_precede_log_and_baseline_is_matched(self):
        probes = {str(i): [10, 20, 30, 20, 40, 60, 10, 20, 30] for i in range(4)}
        evidence = summarize(probes, [0, 20, 40])
        self.assertEqual(evidence["precursor_log2"], [0, 1, 0])
        self.assertEqual(evidence["label_log2"]["A"], [0, 1, 0])
        self.assertTrue(evidence["dynamic_supported"])

    def test_requires_four_probes_which_pass_at_every_sample(self):
        probes = {str(i): [10, 11, 12, 11, 12, 13] for i in range(4)}
        probes["0"][5] = 8
        evidence = summarize(probes, [0, 20])
        self.assertFalse(evidence["eligible"])
        self.assertIsNone(evidence["precursor_log2"])

    def test_contradictory_biological_labels_do_not_support_a_dynamic_signal(self):
        probes = {str(i): [20, 20, 20, 10, 40, 40] for i in range(4)}
        evidence = summarize(probes, [0, 20])
        self.assertTrue(evidence["eligible"])
        self.assertFalse(evidence["dynamic_supported"])


class PairedExonEvidenceTests(unittest.TestCase):
    def test_leave_one_label_out_uses_linear_means_before_per_probe_median(self):
        signals = {"ps1": [5, 10, 20, 10, 10, 50], "ps2": [5, 10, 20, 10, 10, 50]}
        baseline = exon_curve(signals, "ABC")
        self.assertAlmostEqual(baseline[1], 1.)
        self.assertEqual(exon_curve(signals, "B"), [0, 0])
        self.assertEqual(exon_curve(signals, "BC"), [0, 1])
