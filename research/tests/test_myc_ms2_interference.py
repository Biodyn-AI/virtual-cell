import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_myc_ms2_interference import background_share, deletion_sensitivity, instrument_method


class MycMs2Tests(unittest.TestCase):
    def test_header_read_respects_experiment_and_scan_type(self):
        method = (
            "Experiment 1\r\nEnd Time (min) = 166\r\nScan MasterScan\r\n"
            "Orbitrap Resolution = 60000\r\nFAIMS CV = -50\r\nExclusion duration (s) = 60\r\n"
            "Scan ddMSnScan\r\nIsolation Window (m/z) = 0.7\r\n"
            "HCD Collision Energies (%) = 34\r\nOrbitrap Resolution = 45000\r\nTurboTMT = Off\r\n"
        ).encode("utf-16le") + b"\0\0"
        params = instrument_method(b"X" + method)[0]
        self.assertEqual((params["MS1_resolution"], params["fragment_resolution"]), (60000, 45000))
        self.assertEqual((params["isolation_width_mz"], params["exclusion_seconds"]), (0.7, 60))
        with self.assertRaisesRegex(ValueError, "complete"):
            instrument_method(method[:65])

    def test_nonnegative_linear_mixture_and_impossible_background(self):
        self.assertAlmostEqual(background_share(1.5, 0.8, 0.1), 0.5)
        self.assertAlmostEqual(background_share(1.0, 0.8, 0.0), 0.2)
        self.assertIsNone(background_share(1.5, 0.8, 1.0))
        self.assertEqual(background_share(0.8, 0.8, 0.8), 0)

    def test_exclusion_is_equal_weight_in_log_scale(self):
        sensitivity = deletion_sensitivity([0.4, 0.6, 0.8, 1.1, 1.3])
        self.assertEqual(sensitivity["min_drops_to_positive_log_median"], 2)
        self.assertAlmostEqual(sensitivity["drop_one_max_fold"], (0.8 * 1.1) ** 0.5)
        self.assertIsNone(deletion_sensitivity([0.5, 0.6])["min_drops_to_positive_log_median"])


if __name__ == "__main__":
    unittest.main()
