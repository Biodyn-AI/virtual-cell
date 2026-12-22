"""Small direct checks for the historical decomposition and training-only correction."""
import numpy as np
import pytest

from scripts import repeat_five_gap as gap
from scripts import repeat_five_gating as original
from scripts.repeat_five_smooth import split
from scripts.repeat_surface_score import GRID, WIDTHS


def sample(seed=546):
    rng = np.random.default_rng(seed)
    p = np.sort(rng.random((4, 32, 6, 64)), axis=-1)
    w = rng.dirichlet(np.ones(4), size=(32, 6))
    y = rng.integers(10, size=(32, 6))
    return p, w, y


def test_training_responses_are_exactly_the_three_inner_blocks():
    order = split(2)
    y = np.arange(2*128*6).reshape(2, 128, 6).astype(float)
    for h in range(4):
        corrupt = y.copy()
        for i in range(2):
            corrupt[i, order[h, i]] = np.nan
        answer = gap.retained(corrupt, order, h)
        assert answer.shape == (2, 3, 32, 6)
        for i in range(2):
            expected = np.stack([y[i, order[j, i]] for j in range(4) if j != h])
            np.testing.assert_array_equal(answer[i], expected)
        with pytest.raises(ValueError):
            gap.retained(corrupt, order, (h+1) % 4)
    with pytest.raises(ValueError):
        gap.retained(y, order*0, 0)


def test_centered_terms_use_the_weighted_prediction_difference():
    p, w, y = sample()
    nominee = sum(p[i]*w[..., i, None] for i in range(4))
    rival = p[2]
    truth = (y[..., None] <= GRID[:-1])
    contributions = gap.allocate(p, w, rival, y)
    assert contributions.shape == (3, 6, 4)
    np.testing.assert_allclose(contributions[:, :, 2], 0.)
    risk = gap.losses(np.stack([nominee, rival]), y)
    np.testing.assert_allclose(contributions.sum(-1), risk[1]-risk[0], atol=1e-12)
    np.testing.assert_allclose(contributions[0], contributions[1]+contributions[2], atol=1e-12)
    np.testing.assert_allclose(risk[0, 1], ((nominee-truth).mean(0)**2) @ WIDTHS)
    changed = gap.allocate(p, w, nominee, y)
    np.testing.assert_allclose(changed.sum(-1), 0., atol=1e-12)


def test_affine_oracle_matches_direct_least_squares_without_clipping():
    p, _, y = sample()
    forecasts = np.stack([p, p[::-1]])
    forecasts[:, :, :, 3] = 0.
    outcomes = np.broadcast_to(y, (2, 4, 32, 6))
    m, c = gap.hindsight(forecasts, outcomes)
    assert c[3] == 0.
    for j in range(6):
        x = forecasts[:, :, :, j, :]
        centered = (x-x.mean(2, keepdims=True)).reshape(-1, 64)
        residual = ((outcomes[:, :, :, j, None] <= GRID[:-1])-x).reshape(-1, 64)
        shifted = residual-residual.mean(0)
        regressor = (centered*np.sqrt(WIDTHS)).ravel()
        rhs = (shifted*np.sqrt(WIDTHS)).ravel()
        delta = np.linalg.lstsq(regressor[:, None], rhs, rcond=None)[0][0]
        calibrated = shifted-delta*centered
        np.testing.assert_allclose(m[j], np.mean((residual**2-shifted**2)@WIDTHS), atol=1e-12)
        np.testing.assert_allclose(c[j], np.mean((shifted**2-calibrated**2)@WIDTHS), atol=1e-12)


def test_fit_and_issue_match_scalar_reference_and_original_weights():
    p, _, y = sample()
    p[1] = .25
    inner = np.broadcast_to(p, (2, 3, *p.shape))
    counts = np.broadcast_to(y, (2, 3, *y.shape))
    offset, slope = gap.calibrate(inner, counts)
    residual = (y[..., None] <= GRID[:-1])-p
    np.testing.assert_allclose(offset, .5*residual.mean(1))
    np.testing.assert_array_equal(slope[1], 0.)
    rank = np.arange(1, 17).reshape(4, 4)
    joint = np.broadcast_to(rank/rank.sum(1, keepdims=True), (6, 4, 4))
    scale = np.full((6, 3), .05)
    w = gap.weights(p, scale, joint)
    uv = original.coordinates(original.distances(p.transpose(1, 2, 0, 3)), scale)
    for j in range(6):
        np.testing.assert_allclose(w[:, j], original.memberships(uv[:, j], 'joint')@joint[j])
        for i in (0, 2, 3):
            z = p[i, :, j]-p[i, :, j].mean(0)
            direct = np.sum(z*residual[i, :, j]*WIDTHS)/(2*np.sum(z*z*WIDTHS))
            assert slope[i, j] == pytest.approx(np.clip(direct, -1., 1.))
    out, error = gap.adjust(p, w, offset, slope)
    assert out.shape == (6, 32, 6, 64)
    assert error < 1e-10 and np.all(np.diff(out, axis=-1) >= 0)
    unchanged, _ = gap.adjust(p, w, 0*offset, 0*slope)
    np.testing.assert_allclose(unchanged[2], sum(p[i]*w[..., i, None] for i in range(4)))
    np.testing.assert_allclose(unchanged[-1], p.mean(0))
    with pytest.raises(ValueError):
        gap.calibrate(inner[:, :2], counts[:, :2])
