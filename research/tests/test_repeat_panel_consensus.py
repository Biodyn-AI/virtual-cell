import numpy as np
import pytest

from scripts.repeat_panel_consensus import columns, combine, MODES, fit
from scripts.repeat_surface_score import GRID


def sample():
    rng = np.random.default_rng(42)
    shape = (12, 7, len(GRID)-1)
    names = ['depth_corrected','adapted','kumo',*MODES]
    cdfs = {k:np.sort(rng.random(shape).astype('f'), axis=-1) for k in names}
    return cdfs, rng.integers(30, size=(len(cdfs['adapted']), 20))


def test_equal_forecasts_and_no_query_labels_required():
    cdfs, x = sample()
    copy = {k:cdfs['adapted'] for k in cdfs}
    base, features = columns(copy, x)
    np.testing.assert_allclose(base, copy['adapted'], atol=1e-7)
    assert np.abs(features['previous']).max() < 1e-7
    assert np.abs(features['network']).max() < 1e-7
    assert np.abs(features['network_shared']).max() < 1e-7
    x[:] = 0
    assert np.isfinite(columns(copy, x)[1]['intensity']).all()


def test_projection_and_cell_order_equivariance():
    cdfs, x = sample()
    base, features = columns(cdfs, x)
    weights = {k:(j%9)-4 for j,k in enumerate(features)}
    values = combine(cdfs, x, weights)
    assert values.dtype == np.float32
    assert values.shape == base.shape and values.min() >= 0 and values.max() <= 1
    assert np.all(np.diff(values, axis=-1) >= 0)
    permuted = combine({k:f[::-1] for k,f in cdfs.items()}, x[::-1], weights)
    np.testing.assert_allclose(permuted[::-1], values, atol=1e-7)


def test_labs_weighted_equally_and_held_studies_excluded():
    mats = {'Oxford': [np.eye(3)]*4, 'Cambridge': [np.eye(3)]}
    mats['Cambridge'][0][1, 2] = .2
    coef = fit(['x', 'y'], mats)
    assert coef['x'] == 0.
    assert coef['y'] == pytest.approx(.1/(1+.0002))
    with pytest.raises(ValueError):
        fit(['x', 'y'], {**mats, 'NIH': [np.eye(3)]})
