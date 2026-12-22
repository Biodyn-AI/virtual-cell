import numpy as np
import pytest
from repeat_erythrocyte_volume_native import native_rules


def test_native_continuation_is_conditional_on_latest_measured_volume():
    ans = native_rules(90.0, 94.5, 1.10, 1.16)
    assert ans["direct"] == pytest.approx(90.0 * 1.16)
    assert ans["reanchored"] == pytest.approx(94.5 * 1.16 / 1.1)
    assert ans["capacity_from_first_change"] == pytest.approx(94.5 + 2.7)


def test_lack_of_resolvable_model_motion_retains_level_without_fitting_capacity():
    ans = native_rules(90.0, 91.0, 1.0, 1.0)
    assert np.isfinite(list(ans.values())).all()
    assert ans["capacity_from_first_change"] == 91.0
