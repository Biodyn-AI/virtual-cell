"""Hand checks for the directional citrate rule."""
import numpy as np
import pytest

from scripts import citrate1038 as model
from scripts import citrate1038_score as score


def example():
    rng = np.random.default_rng(128)
    d = np.array([0, 0, 1, 1, 1, 2, 3, 4])
    m = np.arange(1., 9.) / 10
    A = rng.dirichlet(np.ones(6), len(d))
    P = rng.dirichlet(np.ones(6), (len(d), 6))
    R = rng.dirichlet(np.ones(6), 5)[d]
    y = rng.dirichlet(np.ones(6), len(d))
    y[d == 0] = np.nan
    return d, d == 0, m, A, P, R, y


def test_reductions_and_edge_orientation():
    err = np.array([[.1, -.2, 0., -.1, .2, 0.]])
    edges = model.targets(err)
    assert edges.shape == (1, 15)
    np.testing.assert_array_equal(edges[0, :5], [1., .5, 1., 0., .5])
    flow = model.correction(edges)
    np.testing.assert_allclose(flow, [[.6, -.6, 0., -.6, .6, 0.]], atol=1e-14)
    changed = err - .01 * flow
    assert np.abs(changed).sum() < np.abs(err).sum()


def test_manual_design_and_training_scale():
    _, held, _, A, P, R, _ = example()
    u = np.zeros(len(A))
    u[~held] = [1/12, 1/12, 1/12, .25, .25, .25]
    X, scales = model.design(A, P, R, u, 'full')
    assert X.shape == (len(A), 15, 30)
    assert u @ (X**2).sum(2).mean(1) == pytest.approx(1.)
    assert scales[0] == pytest.approx(1 / np.sqrt(6))
    assert scales[2] == pytest.approx(1.)
    assert X[3, 0, 2] * scales[-1] == pytest.approx(-2.)
    np.testing.assert_allclose(X[:, :, 20:] * scales[-1], np.tanh(X[:, :, :10] * scales[-1]))
    A[held], P[held], R[held] = 0., 0., 0.
    alt, factors = model.design(A, P, R, u, 'full')
    np.testing.assert_array_equal(scales, factors)
    np.testing.assert_array_equal(X[~held], alt[~held])


def test_exclusion_and_simplex():
    d, held, m, A, P, R, y = example()
    predictions, stats = model.fit(d, held, m, A, P, R, y)
    assert predictions.shape == (8, 2, 6)
    assert predictions.min() >= 0
    np.testing.assert_allclose(predictions.sum(2), 1., atol=1e-12)
    changes = predictions[1] - A[held]
    np.testing.assert_allclose(changes[0], changes[1], atol=1e-12)
    np.testing.assert_array_equal(stats['edges'][-1], stats['edges'][-2])
    held[0] = False
    y[0] = A[0]
    with pytest.raises(ValueError, match='exclusion'):
        model.fit(d, held, m, A, P, R, y)
    held[0] = True
    with pytest.raises(ValueError, match='exclusion'):
        model.fit(d, held, m, A, P, R, y)


def test_no_error_no_transfer_and_control_inputs():
    d, held, m, A, P, R, y = example()
    pred, _ = model.fit(d, held, m, A, P, R, y)
    alt, _ = model.fit(d, held, m, A, P[:, ::-1], R[:, ::-1], y)
    np.testing.assert_allclose(alt[3], pred[3], atol=1e-12)
    alt, _ = model.fit(d, held, m, A, P[..., ::-1], R, y)
    np.testing.assert_allclose(alt[2], pred[2], atol=1e-12)
    y[~held] = A[~held]
    exact, _ = model.fit(d, held, m, A, P, R, y)
    np.testing.assert_allclose(exact, np.broadcast_to(A[held], exact.shape), atol=1e-12)


def test_designated_order():
    assert model.NAMES[-1] == 'flow1038'
    assert model.NAMES[1] == 'flow1038/pooled'
    assert score.REFERENCES[-2:] == ['bridge1032', 'bridge1032/first']
    assert len(set(score.REFERENCES + model.NAMES)) == 41


def test_directed_pairs_against_augmented_least_squares():
    d, held, m, A, P, R, y = example()
    _, stats = model.fit(d, held, m, A, P, R, y)
    u = np.zeros(len(A))
    u[~held] = [1/12, 1/12, 1/12, .25, .25, .25]
    X, _ = model.design(A, P, R, u, 'full')
    signed = np.sign(y-A)
    # Enumerate both input orders. Reversing the direction reverses both
    # the design and the transfer target and leaves each fitted edge intact.
    rows = list(np.sqrt(.1)*np.eye(30))
    answers = [0.]*30
    for t in np.flatnonzero(~held):
        scale = np.sqrt(u[t]*m[t]/(u @ m)/30)
        for j, (a, b) in enumerate(zip(*np.triu_indices(6, 1))):
            for orientation in [1, -1]:
                rows.append(scale*orientation*X[t, j])
                answers.append(scale*orientation*(signed[t, a]-signed[t, b])/2)
    slope = np.linalg.lstsq(rows, answers, rcond=None)[0]
    np.testing.assert_allclose(slope, stats['coef'][-1], atol=1e-12)
