import numpy as np
from repeat_actd_retention import centered_change, kinetic_forecast, convex_mix


def test_query_cannot_set_library_reference():
    baseline = np.array([3., 1., 5., 8.])
    expression = np.exp2(baseline[:, None] + np.array([[.2, -.3], [.2, -.3], [2, 1], [1, 0]]))
    use = np.array([True, True, False, False])
    before, offsets = centered_change(expression, baseline, use, 0)
    expression[-1] *= 32
    after, new = centered_change(expression, baseline, use, 0)
    np.testing.assert_allclose(new, offsets)
    np.testing.assert_allclose(after[:-1], before[:-1])
    assert abs(after[-1] - before[-1] - 5) < 1e-12


def test_kinetic_fit_uses_only_training_rows():
    x = np.linspace(-1, 1, 42); donor = np.sin(np.arange(42)); y = 1.4*x + .25*donor + .1
    tr = np.arange(42)<25
    pred, coef = kinetic_forecast(x, donor, y, tr)
    altered = y.copy(); altered[~tr] = 100
    np.testing.assert_allclose(kinetic_forecast(x, donor, altered, tr)[0], pred)
    assert np.mean(abs(y[tr]-pred[tr]))<.01 and min(coef[:2])>=0


def test_convex_mix_respects_simplex_and_resists_an_inferior_member():
    a=np.linspace(-2,2,80);columns=np.column_stack([a, -a, .8*a]);weights=convex_mix(columns,a)
    assert min(weights)>=0 and abs(sum(weights)-1)<1e-8 and weights[0]>.95
