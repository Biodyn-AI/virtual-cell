import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from review_golan_lavi_rppa_normalization import check_normalization


def test_asymmetric_t0_plates_and_even_replicate_log_median():
    rows = []
    for rep in range(1, 5):
        for label, control in enumerate((1, 1, 7)):
            rows.append((f'zero{label}_rep{rep}', 0, rep, control, 2 * control))
        rows.append((f'20_rep{rep}', 20, rep, 3 * rep, 6 / rep))
    expected = math.log2(math.sqrt(2 * 3))
    official = {'FOS': {'observed_log2_fold': [0, expected]}, 'MYC': {'observed_log2_fold': [0, -expected]}}
    reviewed = check_normalization(rows, official, [0, 20])
    assert reviewed['FOS']['t0_plate_mean_by_experiment'] == [3] * 4
    assert reviewed['FOS']['max_abs_difference_log2'] == pytest.approx(0)
    assert reviewed['MYC']['max_abs_difference_log2'] == pytest.approx(0)
