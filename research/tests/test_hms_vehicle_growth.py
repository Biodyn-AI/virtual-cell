import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_an_asynchronous_constant_cycle_gives_one_doubling_per_cycle():
    from hms_vehicle_growth import euler_lotka

    assert euler_lotka(np.array([20.,20.,20.])) == pytest.approx(np.log(2)/20)


def test_first_day_forecast_uses_latest_observed_clock_and_recovers_a_mixture():
    from hms_vehicle_growth import recipient_models

    rate = np.log(2)/20
    t = np.arange(0,24,2.)
    n = 100*(.65+.35*np.exp(rate*t))
    model = recipient_models(t,n,np.array([36.,48.]),rate)
    assert model['first_day_exponential'][0] == pytest.approx(n[-1]*(n[-1]/n[0])**((36-22)/22))
    assert model['initial_cycling_mixture'] == pytest.approx(100*(.65+.35*np.exp(rate*np.array([36.,48.]))),rel=.00001)
    with pytest.raises(ValueError):
        recipient_models([0,24,25],[10,20,21],np.array([48.]),rate)


def test_recipient_observations_do_not_enter_the_other_recording_rate():
    from hms_vehicle_growth import other_recordings

    matched = other_recordings('A', [1.,1.], {'A':[100,100], 'B':[2,4], 'C':[8,16]})
    assert np.allclose(matched,[4,8])
