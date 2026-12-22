import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hgf_met_proxy import HOURS, assess, contrasts, met_species, observed


class MetProxyTests(unittest.TestCase):
    def test_met_species_double_counts_only_lumped_phosphodimers(self):
        locations = {"pHGF_Met" + str(i): "Cytoplasm" for i in range(24)}
        locations["Sp_HGF_Met_Met"] = "Cytoplasm"
        weights = {name: 2 for name in locations}
        self.assertEqual(len(met_species(locations, weights)), 24)
        locations["pHGF_Met1"] = "Nucleus"
        with self.assertRaises(ValueError):
            met_species(locations, weights)

    def test_log_contrasts_and_zero_denominator(self):
        model = contrasts([2, 4, 8, 16, 32], [1, 2, 4, 8, 0])
        self.assertEqual(model["paired"], [1, 1, 1, 1, None])
        self.assertEqual(model["shape"], [1, 2, 3, 4])
        self.assertIsNone(assess(model["paired"], [1]*5, False)["mae_log2"])
        self.assertAlmostEqual(assess(model["shape"], [0]*4, True)["mae_log2"], 2.5)

    def test_assay_contrasts_use_log2_space(self):
        header = ["antibody"]+[f"{ligand}_{h}" for ligand in ("HGF", "PBS") for h in HOURS]
        row = ["P-Met_pY1234_Y1235", "2", "3", "4", "5", "6", "1", "1", "1", "1", "1"]
        signal = observed(",".join(header)+"\n"+",".join(row))
        self.assertEqual(signal["paired"], [1, 2, 3, 4, 5])
        self.assertEqual(signal["shape"], [1, 2, 3, 4])
        self.assertTrue(math.isfinite(assess(signal["shape"], signal["shape"], True)["no_change_mae_log2"]))
