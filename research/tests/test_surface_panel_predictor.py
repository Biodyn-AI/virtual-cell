import numpy as np
import pytest

from scripts.surface_panel_predictor import local_controls, checked_public
from scripts.repeat_surface_baselines import local_models
from scripts.repeat_surface_network import GRID


def test_controls_equal_registered_predictors():
    rng = np.random.default_rng(42)
    x, y = rng.poisson(3, (128, 20)), rng.poisson(6, (128, 7))
    query = rng.poisson(3, (32, 20))
    actual = local_controls(x, y, query)
    assert set(actual) == {'marginal', 'ridge_cdf_100', 'ridge_normal_100'}
    for name, value in local_models(x, y, query):
        if name in actual:
            np.testing.assert_array_equal(actual[name], value.astype('float32'))
        if name == 'ridge_normal_100':
            break


def test_reject_misaligned_public_predictions(tmp_path):
    p = tmp_path / 'public.npz'
    ids = np.arange(768)
    cdf = np.zeros((768, 7, len(GRID)-1))
    np.savez(p, ids=ids, cdf=cdf, source='digest')
    np.testing.assert_equal(checked_public(p, 'digest', ids), cdf)
    with pytest.raises(ValueError):
        checked_public(p, 'other', ids)
    with pytest.raises(ValueError):
        checked_public(p, 'digest', ids[::-1])


def test_optional_depth_checkpoint_must_match_the_fitted_coefficients(tmp_path):
    import hashlib
    import json
    import torch
    from scripts.repeat_surface_capture import CaptureEstimator
    from scripts.surface_panel_predictor import depth_components

    p = tmp_path / 'depth_none.pt'
    torch.save(CaptureEstimator(head='mixture').state_dict(), p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    spec = tmp_path / 'fit.json'
    spec.write_text(json.dumps({'network_sha256': digest, 'depth_corrected': {'adapted': .7}}))
    model, correction = depth_components(tmp_path, spec)
    assert model.training is False and correction == {'adapted': .7}
    p.write_bytes(b'wrong checkpoint')
    with pytest.raises(ValueError, match='checkpoint'):
        depth_components(tmp_path, spec)
