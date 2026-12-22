import numpy as np
import pytest
from scripts.transfer1096 import fit_weights, apply_weights, MEMBERS


def test_weights_resist_scale_and_preserve_simplex():
    loss = np.diag(np.arange(1., len(MEMBERS)+1))
    w = fit_weights([loss, loss*1.e8])
    np.testing.assert_allclose(w, fit_weights([loss]), atol=1e-8)
    np.testing.assert_allclose(w.sum(), 1.)
    assert np.all(np.diff(w)<0) and np.min(w)>=0


def test_weights_depend_on_predictions_by_name():
    forecasts = {k:np.full((2,3),i) for i,k in reversed(list(enumerate(MEMBERS)))}
    np.testing.assert_equal(apply_weights(forecasts, np.eye(len(MEMBERS))[2]), np.full((2,3),2.))
    with pytest.raises(KeyError):
        apply_weights({}, np.ones(len(MEMBERS)) / len(MEMBERS))


def test_reject_bad_reference():
    with pytest.raises(ValueError):
        fit_weights([np.zeros((len(MEMBERS),)*2)])
