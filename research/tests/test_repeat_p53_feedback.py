import numpy as np

from repeat_p53_feedback import harmonic, scales, calendar_bank


def test_harmonic_reproduces_analytic_three_step_forecast():
    time = np.arange(15)
    values = (7 + 1.4 * np.cos(2*np.pi*time/8))[None, :]
    pred, _ = harmonic(values, 8, decay=1, penalty=0)
    np.testing.assert_allclose(pred, 7+1.4*np.cos(2*np.pi*17/8), atol=1e-10)


def test_persistence_and_seasonality_have_the_correct_forecast_clock():
    values = np.tile(np.arange(19.), (4,1))
    fields = np.array(["A","A","B","B"])
    bank = calendar_bank(values, fields)
    np.testing.assert_array_equal(bank["persistence"], values[:,-1])
    np.testing.assert_array_equal(bank["repeat_8"], values[:,13])
    assert np.isfinite(scales(np.ones((4,19)))).all()
