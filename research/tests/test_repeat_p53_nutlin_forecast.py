import numpy as np
from repeat_p53_nutlin_forecast import phase_bank


def test_recurrence_reads_only_measured_phase_and_handles_early_calendar():
    t = np.arange(19.)
    z = np.stack([t, 2*t+3])
    forecasts = phase_bank(z, 8.)
    assert np.allclose(forecasts['season_last'], z[:, 13])
    assert np.allclose(forecasts['season_average'], z[:, [5,13]].mean(axis=1))
    short = phase_bank(z[:, :6], 17.)
    assert np.allclose(short['season_last'], z[:, :6].mean(axis=1))
