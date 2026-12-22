import numpy as np
import pytest

from scripts import repeat_panel_probability as model
from scripts.repeat_surface_score import WIDTHS, GRID


def sample():
    rng = np.random.default_rng(413)
    x = rng.poisson(3, (128, 7))
    y = rng.poisson(3, (128, 6))
    query = rng.poisson(5, (20, 7))
    forecasts = {k:np.sort(rng.random((20, 6, 64)), axis=-1) for k in model.SOURCES}
    reference = np.sort(rng.random((2, 128, 6, 64)), axis=-1)
    return x, y, query, forecasts, reference


def test_match_query_and_paired_order():
    x, y, q, field, ref = sample()
    base, terms = model.design(x, y, q, field, ref)
    other, columns = model.design(x[::-1], y[::-1], q[::-1], {k:v[::-1] for k,v in field.items()},
                                  ref[:, ::-1])
    np.testing.assert_array_equal(base, field['channel'])
    np.testing.assert_array_equal(other, base[::-1])
    assert list(terms) == list(columns)
    for k,t in terms.items():
        assert t.shape == base.shape
        np.testing.assert_allclose(t, columns[k][::-1], atol=1e-10, rtol=0)


def test_no_hidden_or_ineligible_channels():
    x, y, q, field, ref = sample()
    with pytest.raises(ValueError):
        model.design(x, y, np.c_[q, y[:len(q)]], field, ref)
    with pytest.raises(ValueError):
        model.design(x, y, q, dict(field, truth=field['channel']), ref)
    with pytest.raises(ValueError):
        model.design(x, y, q, field, ref[:, 1:])


def test_projected_predictions_and_valid_gram():
    x, y, q, field, ref = sample()
    base, terms = model.design(x, y, q, field, ref)
    truth = y[:len(q)]
    labels, gram = model.moments(base, terms, truth)
    rng = np.random.default_rng(1)
    coef = rng.normal(size=len(labels))
    proposed = base + sum(coef[i] * terms[k] for i,k in enumerate(labels))
    score = (((proposed - (truth[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean()
    w = np.r_[coef, -1]
    np.testing.assert_allclose(w @ gram @ w, score, atol=1e-11, rtol=0)
    projected = model.apply(base, terms, dict(zip(labels, coef)))
    assert np.diff(projected).min() >= 0 and projected.min() >= 0 and projected.max() <= 1
    assert (((projected.astype(float) - (truth[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean() < score


def test_held_site_cannot_change_coefficients():
    x, y, q, field, ref = sample()
    base, terms = model.design(x, y, q, field, ref)
    names, gram = model.moments(base, terms, y[:len(q)])
    records = {k: np.stack([gram]*(i+1)) for i,k in enumerate('abcd')}
    earlier = model.fit(names, records, 'a')
    records['a'] *= 1e5
    assert earlier == model.fit(names, records, 'a')
    assert set(earlier) == set(model.ARMS)
    assert set(earlier['probability']) == set(terms)
    assert all(len(earlier[k]) < len(terms) for k in model.ARMS[:-1])
    with pytest.raises(ValueError):
        model.fit(names, records, 'e')
