"""Calibrate only from historical errors, giving each pair equal influence."""
import numpy as np
import pytest

from scripts.repeat_nci_surface_bias import design, fit, objective


def sample():
    rng = np.random.default_rng(42)
    names = ['pooled', 'neural_stack', 'per_dose', 'tree_stack', 'minimum', 'nci']
    bank = {k: rng.normal(40, 30, (15, 8)) for k in names}
    return bank, np.repeat(['A', 'B', 'C'], 5), np.arange(15)//3


def test_global_line_and_unknown_effects():
    bank, lines, _ = sample()
    base, z = design(bank, lines, ['B', 'A'])
    np.testing.assert_array_equal(base, .5*(bank['pooled']+bank['neural_stack']))
    assert z.shape == (120, 23)
    np.testing.assert_array_equal(z[-40:, -4:], 0.)
    np.testing.assert_array_equal(z[:40, -4:-2], np.tile([0., 1.], (40, 1)))
    np.testing.assert_allclose(z[:, 5:13].sum(1), 1.)
    assert np.abs(z[:, 14:19]).max() <= 4.
    with pytest.raises(ValueError):
        design(bank, lines, ['A', 'A'])


def test_weighted_gradient_and_intercept_penalty():
    rng = np.random.default_rng(289)
    z = rng.normal(size=(21, 7))
    z[:, 0] = 1.
    target = rng.normal(size=21)
    weights = rng.dirichlet(np.ones(21))
    b = rng.normal(size=7)
    def loss(beta):
        return objective(beta, z, target, weights)[0]
    numeric = [(loss(b+v)-loss(b-v))/2.e-5 for v in 1.e-5*np.eye(7)]
    np.testing.assert_allclose(objective(b, z, target, weights)[1], numeric, atol=1e-8)
    np.testing.assert_allclose(loss(b), objective(b-np.eye(7)[0], z, target-1., weights)[0])


def test_duplicate_whole_pair_preserves_fit_and_constant_bias_is_learned():
    bank, lines, pairs = sample()
    _, z = design(bank, lines, ['A', 'B', 'C'])
    b = fit(z, np.full((len(lines), 8), 3.), pairs)
    np.testing.assert_allclose(b, np.r_[3., np.zeros(z.shape[1]-1)], atol=1.e-6)
    y = np.random.default_rng(32).normal(size=(len(lines), 8))
    b = fit(z, y, pairs)
    idx = np.r_[0:15, 0:3]
    copy = z.reshape(15, 8, -1)[idx].reshape(-1, z.shape[1])
    np.testing.assert_allclose(b, fit(copy, y[idx], pairs[idx]), atol=1e-6)


def test_precision_loss_near_solution_requires_an_independent_gradient(monkeypatch):
    import scripts.repeat_nci_surface_bias as bias
    from types import SimpleNamespace

    # A stalled line search cannot certify a solution using its cached gradient.
    proposal = SimpleNamespace(x=np.array([2.0008, .0001]), jac=np.zeros(2), fun=0.,
                               message='stalled')
    monkeypatch.setattr(bias, 'minimize', lambda *args, **kwargs: proposal)
    z = np.column_stack([np.ones(16), np.linspace(-1., 1., 16)])
    b = fit(z, np.full((2, 8), 2.), np.arange(2))
    np.testing.assert_allclose(b, [2., 0.], atol=1.e-8)
