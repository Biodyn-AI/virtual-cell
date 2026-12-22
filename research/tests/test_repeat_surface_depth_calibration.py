import numpy as np
import pytest

from scripts.repeat_surface_depth_calibration import columns, calibrated, load_difference, fit
from scripts.repeat_surface_fusion import moments
from scripts.repeat_surface_fusion_lean import REQUIRED
from scripts.repeat_surface_score import WIDTHS


def test_cross_marker_disagreement_omits_marker_itself_and_calibrates_units():
    delta = np.zeros((8, 7, len(WIDTHS)))
    delta[:, 0] = .10
    change = load_difference(delta)
    np.testing.assert_array_equal(change[:, 0], 0.)
    np.testing.assert_allclose(change[:, 1:], .10*WIDTHS.sum()/6)


def fixture():
    rng = np.random.default_rng(16)
    cdfs = {k: np.sort(rng.random((8, 7, len(WIDTHS))), -1) for k in (*REQUIRED, 'adapted')}
    query = rng.poisson(12, size=(8, 20))
    return cdfs, query, rng.poisson(10, size=(8, 7))


def test_ablation_and_full_fit_use_only_deployment_inputs():
    cdf, query, observed = fixture()
    base, terms = columns(cdf, query)
    keys, gram = moments(base, terms, observed)
    full, ablated = fit(keys, gram)
    assert 'adapted' in full and not any(k.startswith('adapted') for k in ablated)
    predicted = calibrated(cdf, query, full)
    assert predicted.shape == base.shape and predicted.dtype == np.float32
    assert predicted.min() >= 0 and predicted.max() <= 1 and np.diff(predicted).min() >= 0
    before = calibrated(cdf, query, ablated)
    del cdf['adapted']
    np.testing.assert_array_equal(before, calibrated(cdf, query, ablated))
    with pytest.raises(KeyError):
        calibrated(cdf, query, full)


def test_order_of_query_cells_does_not_change_fitted_predictions():
    cdf, query, observed = fixture()
    weights, _ = fit(*moments(*columns(cdf, query), observed))
    before = calibrated(cdf, query, weights)
    perm = np.array([4, 0, 3, 5, 6, 7, 2, 1])
    after = calibrated({k: v[perm] for k, v in cdf.items()}, query[perm], weights)
    np.testing.assert_allclose(after, before[perm], atol=1e-7)
