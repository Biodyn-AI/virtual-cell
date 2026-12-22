"""Verify paired posterior patterns without requiring an installed CytoVI model."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import repeat_pattern_cytovi as model
from scripts import repeat_surface_cytovi as parent
from scripts.repeat_pattern_target import BITS, thresholds
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_network import GRID


def test_joint_draws_retain_dependence_bit_order_and_exact_cutoff_ties():
    cut = GRID[[0, 1, 4, 17, 26, 63]]
    boundary = np.log(1.5 + cut)
    draws = np.broadcast_to(boundary[None, :, None], (768, 6, 256)).copy()
    draws[:, :, :64] = np.nextafter(boundary[:, None], np.inf)
    draws[:, [0, 5], 64:96] = np.nextafter(boundary[[0, 5], None], np.inf)
    draws[1, :, :] = -1
    cdf_expected = parent.count_cdf(draws, np.zeros(6), np.ones(6))
    joint, cdf = model.from_draws(draws, np.zeros(6), np.ones(6), cut)
    assert joint.shape == (768, 64) and joint.dtype == np.float64
    assert cdf.shape == (768, 6, 64) and cdf.dtype == np.float32
    expected = np.zeros_like(joint)
    expected[:, [0, 33, 63]] = [.625, .125, .25]
    expected[1] = np.eye(64)[0]
    np.testing.assert_array_equal(joint, expected)
    np.testing.assert_array_equal(cdf, cdf_expected)
    np.testing.assert_array_equal(joint @ BITS, 1 - cdf[:, np.arange(6), np.searchsorted(GRID, cut)])


def test_reject_invalid_draws_and_disagreement(monkeypatch):
    draws = np.zeros((768, 6, 256))
    args = (np.zeros(6), np.ones(6), GRID[:6])
    with pytest.raises(ValueError):
        model.from_draws(draws[:, :, :-1], *args)
    draws[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        model.from_draws(draws, *args)
    draws[0, 0, 0] = 0
    monkeypatch.setattr(parent, 'count_cdf', lambda *_: np.zeros((768, 6, 64), np.float32))
    with pytest.raises(ValueError, match='marginal'):
        model.from_draws(draws, *args)


@pytest.mark.parametrize('width', [6, 7])
def test_predict_matches_registered_parent_panel_and_draw_contract(monkeypatch, width):
    rng = np.random.default_rng(42)
    x, query = rng.poisson(3, (128, 7)), rng.poisson(4, (768, 7))
    y = rng.poisson(5, (128, 6))
    y[:, 1] = 0
    values, mask, center, scale = parent.scaled_panel(x, y, query)
    keep = [i for i, label in enumerate(INPUTS) if width == 7 or label != 'CD69']
    inputs = tuple(INPUTS[i] for i in keep)
    columns = keep + list(range(7, 13))
    draws = rng.standard_normal((768, 6, 256), dtype=np.float32)
    fake = SimpleNamespace(settings=SimpleNamespace(seed=None))

    class Model:
        @staticmethod
        def setup_anndata(panel, nan_layer):
            assert fake.settings.seed == 208
            assert panel.var_names == inputs + TARGETS and nan_layer == 'observed'
            np.testing.assert_array_equal(panel.X, values[:, columns])
            np.testing.assert_array_equal(panel.layers[nan_layer], mask[:, columns])

        def __init__(self, panel, **kwargs):
            self.backbone_markers = inputs
            assert kwargs == dict(encode_backbone_only=True, protein_likelihood='normal',
                                  n_hidden=128, n_latent=8, prior_mixture=True)

        def train(self, **kwargs):
            assert kwargs == dict(max_epochs=100, lr=.0025, batch_size=224, n_epochs_kl_warmup=50,
                                  accelerator='cpu', devices=1, train_size=1., early_stopping=False,
                                  adversarial_classifier=False, enable_checkpointing=False,
                                  enable_progress_bar=False, enable_model_summary=False, logger=False)

        def posterior_predictive_sample(self, indices, protein_list, n_samples, batch_size):
            np.testing.assert_array_equal(indices, np.arange(128, 896))
            assert protein_list == list(TARGETS) and n_samples == 256 and batch_size == 64
            return draws

    ad = SimpleNamespace(AnnData=lambda X: SimpleNamespace(X=X, layers={}))
    monkeypatch.setitem(sys.modules, 'anndata', ad)
    monkeypatch.setattr(parent, 'runtime', lambda: (fake, Model))
    joint, cdf = model.predict(x[:, keep], y, query[:, keep])
    np.testing.assert_array_equal(cdf, parent.count_cdf(draws, center, scale))
    # Independent nearest-integer conversion for draws away from exact ties.
    counts = np.rint(np.expm1(draws * scale[None, :, None] + center[None, :, None])).clip(0)
    patterns = ((counts > thresholds(y)[None, :, None]) * (1 << np.arange(6))[None, :, None]).sum(1)
    expected = np.array([np.bincount(row, minlength=64) for row in patterns]) / 256
    np.testing.assert_array_equal(joint, expected)


def test_predict_requires_registered_raw_inputs():
    x = np.ones((128, 7), int)
    y = x[:, :6]
    q = np.ones((768, 7), int)
    for args in [(x[:16], y[:16], q), (x, y, q[:, :6]), (x, y, q[:-1]), (x, y.astype(float), q),
                 (x[:, :5], y, q[:, :5]), (-x, y, q), (x, y, q.astype(float))]:
        with pytest.raises(ValueError):
            model.predict(*args)
