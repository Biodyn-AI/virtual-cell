import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from score_flat90_matrigel import signal_scale


class MatrigelScaleTests(unittest.TestCase):
    def test_nontarget_scale_classification_fails_on_unclear_distribution(self):
        self.assertEqual(signal_scale([5.] * 999 + [9.]), "log2")
        self.assertEqual(signal_scale([200.] * 1000), "linear")
        with self.assertRaises(ValueError):
            signal_scale([50.] * 1000)
