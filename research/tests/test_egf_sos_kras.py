from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_active_ras_fraction_and_own_become_distinct_during_a_drifting_control():
    from forecast_egf_sos_kras import fold_observers
    folds = fold_observers({'active': [2., 4.], 'total': [5., 10.]},
                           {'active': [2., 1.], 'total': [5., 5.]})
    assert folds == pytest.approx({'matched_active': 4., 'own_active': 2., 'matched_fraction': 2., 'own_fraction': 1.})
