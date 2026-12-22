import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_egf_metabolites import score_point


def test_equal_weight_for_biological_runs_and_log2_score():
    point = score_point(1.0, [2., 8.])
    assert point["observed_fold"] == pytest.approx(4.)
    assert point["absolute_error_log2"] == pytest.approx(1.)
    assert point["no_change_absolute_error_log2"] == pytest.approx(2.)
    assert point["both_runs_same_direction"]


def test_opposing_biological_runs_and_positive_ratios():
    assert not score_point(0., [.9, 1.1])["both_runs_same_direction"]
    for ratios in ([1., 0.], [math.inf, 1.], [1.]):
        with pytest.raises(ValueError):
            score_point(0., ratios)
