from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_partition_and_vehicle_normalization():
    from rb_growth_gate_model import growth_change
    rate = np.log(2) / 12
    assert growth_change(.5, .5, rate, 12) == pytest.approx(0)
    assert growth_change(0, 1, rate, 12) == pytest.approx(-1)
    assert growth_change(.5, 1, rate, 12) == pytest.approx(np.log2(1.5 / 2))
    with pytest.raises(ValueError):
        growth_change(1.2, 1, rate, 12)


def test_prefix_momentum_excludes_future_and_handles_actual_clock():
    from rb_growth_gate_score import prefix_gain
    hours = np.array([2, 8, 14, 20, 26, 32])
    values = 2 ** (hours / 10)
    expected = prefix_gain(hours, values, 41)
    values[hours > 24] = .00001
    assert prefix_gain(hours, values, 41) == pytest.approx(expected)
    assert expected == pytest.approx(1.7)


def test_unique_dose_and_field_identity():
    from hms48_source_transfer import match_dose
    assert match_dose(("P", .1), [("P", .10001)]) == ("P", .10001)
    assert match_dose(("P", .1), [("P", .103)]) is None
    with pytest.raises(ValueError):
        match_dose(("P", .1), [("P", .1), ("P", .10001)])


def test_native_drug_leaves_vehicle_unscaled_and_micromolar_to_nanomolar():
    from rb_growth_gate_native import retention
    assert retention(0) == 1
    assert retention(.011) == .5
    assert retention(3) == pytest.approx(11 / 3011)


def test_calibration_uses_only_other_concentrations_and_recovers_known_scale():
    from rb_growth_gate_calibration import fit_fold
    from rb_growth_gate_native import retention
    doses = np.array([.01, .031623, .1, .31623, 1., 3.1623, 10.])
    full = np.logspace(-5, 3, 100)
    curve = (np.log10(full), np.log2(retention(full)))
    measured = np.log2(retention(.1 * doses))
    train = np.arange(len(doses)) != 3
    first = fit_fold(doses[train], measured[train], doses[~train], curve)
    measured[3] = -99
    second = fit_fold(doses[train], measured[train], doses[~train], curve)
    assert first == second
    assert first["parameters"]["occupancy_multiplier"] == pytest.approx(.1, rel=1e-4)
    assert first["log2_forecast"]["occupancy_scaled"][0] == pytest.approx(np.log2(retention(.1 * doses[3])))
