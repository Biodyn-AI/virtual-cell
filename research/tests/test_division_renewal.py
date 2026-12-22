from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_conditional_hazard_memoryless_and_quiescent_tail():
    from division_renewal import event_probability
    ages = np.array([0, 10, 120.])
    assert np.allclose(event_probability(ages, 12, [24, 1, 1]), 1 - np.exp(-.5))
    assert event_probability(ages, 12, [24, 2, .7])[-1] < .0001


def test_kaplan_meier_handles_censoring_and_ties_before_next_risk_set():
    from division_renewal import km_table, km_risk
    table = km_table([2, 2, 3, 4], [1, 0, 1, 0])
    assert km_risk([0], 2, table)[0] == pytest.approx(.25)
    assert km_risk([2], 1, table)[0] == pytest.approx(.5)


def test_landmark_uses_true_previous_mitosis_and_no_future_features():
    from division_renewal import rpe_samples
    history = np.zeros((3, 500))
    t = 500 - 295 + 72
    history[0, [t-48, t+30]] = 1
    history[1, t-30] = 1
    history[2, t+10] = 1
    ages, labels, ids = rpe_samples(history, 12)
    assert list(ids) == [0, 1]
    assert list(ages) == [8, 5]
    assert list(labels) == [1, 0]
