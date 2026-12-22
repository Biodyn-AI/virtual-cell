import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_myc_study_platforms import arm_contrast, common_summary, region_summary


class PlatformContrastTests(unittest.TestCase):
    def test_time_matched_arm_decomposition(self):
        protein = dict(EGF_1=1, PBS_1=0, EGF_24=2, PBS_24=2)
        summary = arm_contrast(protein, 'EGF')
        self.assertEqual(summary['EGF_over_PBS_1h'], 2)
        self.assertEqual(summary['EGF_over_PBS_24h'], 1)
        self.assertEqual(summary['EGF_24_over_1']/summary['PBS_24_over_1'], 0.5)

    def test_target_excluded_from_panel_center_and_regression(self):
        # Other proteins follow a single affine offset. MYC is deliberately discordant.
        pairs = dict(A=(-1, 0), B=(0, 1), C=(1, 2), MYC=(-1, 2))
        summary = common_summary(pairs)
        self.assertEqual(summary['reference_n'], 3)
        self.assertAlmostEqual(summary['RPPA_predicted_MYC_fold'], 1)
        self.assertAlmostEqual(summary['MYC_discrepancy_after_panel_center_fold'], 4)
        self.assertAlmostEqual(summary['rank_correlation'], 1)

    def test_nested_and_adjacent_intervals(self):
        r = region_summary([(10, 15, 1), (12, 18, -1), (18, 20, -1), (25, 28, -2)])
        self.assertEqual(r['region_count'], 3)
        self.assertEqual(r['region_equal_weight_fold'], 0.5)
        self.assertEqual(r['one_region_omitted_fold_range'], [2**-1.5, 2**-0.5])

    def test_invalid_intervals(self):
        with self.assertRaises(ValueError):
            region_summary([(12, 12, 1)])


class ConditionalForecastTests(unittest.TestCase):
    def test_no_target_or_component_enters_calibration(self):
        from compare_myc_study_platforms import conditional_forecast
        early = {'EGF':1., 'OSM':2., 'TGFB':3., 'EGF_OSM':4.}
        late = {'EGF':201., 'OSM':102., 'TGFB':3.5, 'EGF_OSM':17.}
        forecast = conditional_forecast('EGF_OSM', early,late,-0.25)
        self.assertEqual(forecast['references'], ['TGFB'])
        self.assertEqual(forecast['predicted_log2']['vehicle_corrected'], 4.25)
        self.assertEqual(forecast['predicted_log2']['reference_time_change'], 4.5)
        late['EGF_OSM'] *= 2
        self.assertEqual(forecast['predicted_log2'], conditional_forecast('EGF_OSM',early,late,-0.25)['predicted_log2'])
