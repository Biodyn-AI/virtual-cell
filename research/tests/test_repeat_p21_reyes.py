import numpy as np
from repeat_p21_reyes import native_driver, reference_rates, calibrate


def test_native_driver_runs_without_future_observations_and_respects_published_basal_level():
    d = np.array([4., 5., 6., 8.])
    history = native_driver(d, "flat")
    assert len(history) == len(d)+3 and np.isclose(history[0],.05) and np.isclose(history[-1],1.)
    np.testing.assert_array_equal(native_driver(np.full(4,42.),"slope"),np.full(7,.05))
    rates = reference_rates(.2, [10.,15.])
    assert np.isclose(rates[0], (.22*60)*.2/(.67+.2)-.0066*60*10)


def test_native_readout_is_future_blind_and_recovers_known_units():
    state=np.arange(1.,23.)
    z=10.+3.*state[:19]
    assert np.isclose(calibrate(z[None,:],state)[0],10.+3.*state[-1])
