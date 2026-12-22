from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from forecast_class_i_a66 import class_i_targets, lipid_multiplicities, stimulus_excess_ratio


class ClassIChannelTest(unittest.TestCase):
    def test_changes_only_receptor_class_one_catalysis(self):
        annotations = {f'vRP{i}_{j}': (f'p{i}_{j}', 1.) for i in (30, 33) for j in range(1, 30)}
        selected = class_i_targets(annotations)
        self.assertEqual(set(selected), {f'vRP30_{j}' for j in range(1, 30)})
        with self.assertRaises(ValueError):
            class_i_targets({k: v for k, v in annotations.items() if k != 'vRP30_9'})

    def test_lipid_complex_with_two_molecules_contributes_twice(self):
        species = ['PIP3', 'PIP3_AKT', 'PIP3_PDK1', 'PIP3_pAKT', 'PIP3_ppAKT', 'PIP3_PTEN',
                   'PIP3_AKT_PIP3_PDK1', 'PIP3_pAKT_mTORC2', 'PI3P', 'DAG']
        weights = lipid_multiplicities(species)
        self.assertEqual(sum(weights.values()), 9)
        self.assertEqual(weights['PIP3_AKT_PIP3_PDK1'], 2)
        self.assertNotIn('PI3P', weights)
        with self.assertRaises(ValueError):
            lipid_multiplicities(species + ['PIP3_unknown'])

    def test_corrects_each_stimulus_for_its_matched_mock(self):
        self.assertAlmostEqual(stimulus_excess_ratio(17., 11., 9., 7.), 1/3)
        with self.assertRaises(ValueError):
            stimulus_excess_ratio(10., 10., 9., 7.)
