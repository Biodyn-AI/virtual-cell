"""Check full-context settings and isolation of the 70-input calibration."""
import numpy as np
import pytest

from scripts.repeat_percentile_dpt import NAMES, estimate, fit


def test_identical_context_and_constant_fallback():
    class Model:
        def fit(self, x, y):
            np.testing.assert_array_equal(x, train)
            np.testing.assert_array_equal(y, labels)

        def predict(self, q, **kwargs):
            np.testing.assert_array_equal(q, query)
            assert kwargs == dict(n_ensembles=8, context_size=len(train), batch_size=16384,
                                  seed=42, output_type='mean')
            return q[:, 0]
    train = np.ones((256, 18))
    labels = np.linspace(.1, .9, 256)
    query = np.random.default_rng(42).normal(size=(120, 18))
    np.testing.assert_array_equal(estimate(Model(), train, labels, query), query[:, 0])
    np.testing.assert_array_equal(estimate(None, train, np.full(256, .5), query), .5)
    with pytest.raises(ValueError):
        estimate(Model(), train, labels[:-1], query)


def test_dpt_swap_and_full_fit_omit_receiving_site():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 90, 70))
    gram = dict(enumerate(x.transpose(0, 2, 1) @ x / 90))
    fitted = fit(gram, 1, NAMES)
    assert list(fitted) == ['dpt_replace', 'dpt_joint']
    assert fitted['dpt_replace'][61:63].tolist() == [0., 0.]
    gram[1][:] = np.nan
    masked = fit(gram, 1, NAMES)
    for k, w in fitted.items():
        assert w.sum() == pytest.approx(1.)
        np.testing.assert_array_equal(w, masked[k])
    with pytest.raises(ValueError):
        fit(gram, 1, NAMES[::-1])
    with pytest.raises(ValueError):
        fit(gram, 3, NAMES)
