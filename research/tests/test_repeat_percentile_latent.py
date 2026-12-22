"""Check the frozen encoder, reference folds and cross-marker correction."""
import numpy as np
import pytest
import torch

from scripts.repeat_percentile_cohort import fit
from scripts.repeat_percentile_latent import encode, calibrate, coefficients
from scripts.repeat_percentile_sixteen import count_ranks
from scripts.repeat_sparse_distill import new_model, sparse


def test_query_reproduction_and_target_masking():
    rng = np.random.default_rng(42)
    torch.manual_seed(12)
    nets = [new_model().eval() for _ in range(2)]
    x, y = rng.poisson(5, (2, 128, 6))
    q = rng.poisson(6, (19, 6))
    ref = torch.tensor(np.column_stack((np.insert(x, 4, 0, axis=1), y)), dtype=torch.float32)[None]
    visible = torch.tensor(np.insert(q, 4, 0, axis=1), dtype=torch.float32)[None]
    with torch.inference_mode():
        direct = torch.stack([sparse(net, ref, visible)[0] for net in nets]).double().mean(0).numpy()
    cdf, hidden = encode(nets, x, y, q)
    np.testing.assert_array_equal(count_ranks(cdf[128:]), count_ranks(direct))
    assert hidden.shape == (147, 384)
    altered = y.copy()
    altered[:16] += 17
    other_cdf, other_hidden = encode(nets, x, altered, q)
    np.testing.assert_array_equal(other_cdf[:16], cdf[:16])
    np.testing.assert_array_equal(other_hidden[:16], hidden[:16])
    assert not np.array_equal(other_hidden[16:], hidden[16:])
    assert all(not model.output[0]._forward_hooks for model in nets)


def test_principal_axes_match_explicit_calibration_and_rotate_back():
    rng = np.random.default_rng(5)
    features = rng.normal(size=(24, 5))
    gram = features @ features.T
    errors = rng.normal(size=(24, 6))
    plain, coupled = coefficients(gram, errors, 8)
    np.testing.assert_allclose(plain, fit(gram, errors, 8)[0], atol=1e-12)
    centered = errors.reshape(3, 8, 6)
    centered = (centered-centered.mean(1, keepdims=True)).reshape(24, 6)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    reference = fit(gram, errors @ axes.T, 8)[0] @ axes
    np.testing.assert_allclose(coupled, reference, atol=1e-10)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    rotated = coefficients(gram, errors @ rotation, 8)[1]
    np.testing.assert_allclose(rotated, coupled @ rotation, atol=1e-10)


def test_variable_query_lengths_reordering_and_flat_markers():
    rng = np.random.default_rng(6)
    rows = [(rng.normal(size=(n, 18)), rng.normal(size=(n, 384)),
             rng.random((n, 6)), rng.poisson(5, size=(128, 6))) for n in (141, 147)]
    rows[0][1].fill(0.)
    ordered = calibrate(rows)
    reverse = calibrate(rows[::-1])
    assert list(ordered) == ['rank_profile', 'latent_independent', 'latent_joint']
    for k, estimates in ordered.items():
        assert [v.shape for v in estimates] == [(13, 6), (19, 6)]
        for p, r in zip(estimates, reverse[k][::-1]):
            assert p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p, r, atol=1.e-10)
    with pytest.raises(ValueError):
        calibrate(rows[:1])
    with pytest.raises(ValueError):
        calibrate([rows[0], (*rows[1][:-1], rows[1][-1][:-1])])
