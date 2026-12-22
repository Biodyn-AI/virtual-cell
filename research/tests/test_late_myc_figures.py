import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_late_myc_figures import band_signal, color_peaks, interlane_gaps, modal_fold


class LateMycFigureTests(unittest.TestCase):
    def test_color_assignment_and_decade_calibration(self):
        region = np.full((5, 30, 3), 255, dtype=int)
        for x, color in [(2, (58, 58, 58)), (8, (5, 155, 4)), (22, (6, 5, 187))]:
            region[:, x:x + 2] = color
        peaks = color_peaks(region, dark_cutoff=120, separation=45)
        self.assertEqual(peaks, {"no_GF": 2.5, "IGF1": 8.5, "EGF": 22.5})
        self.assertAlmostEqual(modal_fold(peaks, 20), 10)
        region[:, 22:24] = 255
        with self.assertRaisesRegex(ValueError, "EGF"):
            color_peaks(region, 120, 45)

    def test_lane_edges_follow_each_individual_blot_strip(self):
        strip = np.full((4, 20), 50, dtype=int)
        strip[0:2, [2, 9, 17]] = 210
        strip[2:4, [4, 11, 18]] = 210
        windows = [(1, 5), (8, 12), (16, 19)]
        self.assertEqual(interlane_gaps(strip, (0, 2), windows), [2, 9, 17])
        self.assertEqual(interlane_gaps(strip, (2, 4), windows), [4, 11, 18])

    def test_background_adjusted_integrated_density(self):
        image = np.full((6, 7), 220, dtype=int)
        image[1:4, 2:5] = 180
        self.assertEqual(band_signal(image, (2, 5), (1, 4), [image[4:6, 2:5]]), 360)
        with self.assertRaisesRegex(ValueError, "positive"):
            band_signal(image, (2, 5), (4, 6), [image[4:6, 2:5]])


if __name__ == "__main__":
    unittest.main()
