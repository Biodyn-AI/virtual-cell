from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_tgfb_egf_production import effective_signal, production_gain
from simulate_mcf10a_tgfb_response import coexposure_inputs, positive_funding_times


def test_only_the_persistent_input_retains_a_past_peak():
    signal = np.array([0., .5, .25, .1])
    assert effective_signal(signal, "direct").tolist() == [0., .5, .25, .1]
    assert effective_signal(signal, "persistent").tolist() == [0., .5, .5, .5]
    with pytest.raises(ValueError):
        effective_signal(signal, "unregistered")


def test_calibration_respects_positive_rna_birth_and_replays_interior_fold():
    assert production_gain(-3., .5) == -.95
    assert production_gain(4., .5) == 3.
    assert np.log2(1 + production_gain(-.5, .8)*.8) == pytest.approx(-.5)
    with pytest.raises(ValueError):
        production_gain(0., 0.)


def test_conditional_program_only_runs_the_enrolled_treatments():
    program, signal = coexposure_inputs("coexposure-persistent", [500.], True, False)
    assert "MYC" in program["edited_births"]
    assert np.all(np.diff(signal) >= 0)
    for dose, withdrawal, alternate_myc in (([200.],True,False), ([500.],False,False), ([500.],True,True)):
        with pytest.raises(ValueError):
            coexposure_inputs("coexposure-persistent", dose, withdrawal, alternate_myc)


def test_finite_ledger_receives_the_two_day_coexposure_clock(monkeypatch):
    import simulate_mcf10a_gefitinib as runner

    def observe(*args, **kwargs):
        assert kwargs["max_minutes"] == 2880
        raise StopIteration

    monkeypatch.setattr(runner.finite, "funding_simulation", observe)
    with pytest.raises(StopIteration):
        runner.funded(None, [], {}, {}, [], "tight", [0, 2880], maximum_minutes=2880)


def test_funding_stops_before_exhaustion_without_changing_rna_clock():
    grid = np.arange(0., 26., 5.)
    times, bound = positive_funding_times(grid, np.array([5., 4., 3., 2., 0., -1.]), [0., 10., 25.])
    assert times == [0., 10., 15.]
    assert bound == [15., 20.]
    times, bound = positive_funding_times(grid, np.ones(6), [0., 10., 25.])
    assert times == [0., 10., 25.] and bound is None
