from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from division_transfer_v2_model import duration_model, division_probability, landmarks


def test_future_changes_do_not_change_the_available_phase_history():
    first = list(landmarks([3, 5, 9]))
    later = list(landmarks([3, 11, 14]))
    assert first[1][:2] == later[1][:2] == ((3,), 1)
    assert first[3][:2] == ((3, 5), 0)
    assert list(landmarks([1, 1, 2])) == [((1, 1), 0, 1)]


def test_final_phase_residual_is_conditional_lognormal_probability():
    d = np.array([[4, 6, 2], [8, 6.1, 3], [6, 6.2, 4], [9, 6.3, 7.0]])
    model = duration_model({"A": d}, False, 0)
    mu, var = np.log(d[:, 2]).mean(), np.log(d[:, 2]).var(ddof=1)
    sf = lambda t: ndtr((mu - np.log(t)) / np.sqrt(var))
    assert division_probability(model, (4, 6), 3) == pytest.approx(1 - sf(5) / sf(3), abs=1e-8)
    assert 0 <= division_probability(model, (4, 6), 3000) <= 1


def test_correlated_completed_phase_updates_the_remaining_clock():
    d = np.array([[4, 6, 2], [6, 5, 3], [8, 6, 4], [12, 5, 6], [16, 7, 8.0]])
    model = duration_model({"A": d}, True, 1)
    assert division_probability(model, (4, 6), 1) > division_probability(model, (16, 6), 1)
    with pytest.raises(ValueError):
        division_probability(model, (4, 0), 1)


def test_terminal_calibration_moves_only_last_location():
    from division_transfer_v2_calibration import pilot_adjust

    d = np.array([[2.0, 4.0, 6.0], [4.0, 6.0, 7.0], [6.0, 8.0, 8.0]])
    source = duration_model({"A": d}, False, 0.5)
    adjusted = pilot_adjust(source, d, d * [1, 1, 0.5])
    assert adjusted[0][0][:2] == source[0][0][:2]
    assert adjusted[0][0][2] == pytest.approx(source[0][0][2] + 3 / 5 * np.log(0.5))
    assert adjusted[0][1] == source[0][1]


def test_whole_founder_split_is_input_order_invariant():
    from division_transfer_v2_calibration import partition

    rows = [(f"{g}/{i}", str(g), [1, 2, 3]) for g in range(8) for i in range(4)]
    pilot, held = partition(rows, 3)
    assert len(pilot) == 8 and len(held) == 20
    assert not {r[1] for r in pilot}.intersection(r[1] for r in held)
    assert partition(list(reversed(rows)), 3) == (pilot, held)
