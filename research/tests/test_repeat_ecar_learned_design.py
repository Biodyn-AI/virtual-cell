import numpy as np
import pytest

from scripts.repeat_ecar_learned_design import features, pair_losses, ridge
from scripts.repeat_ecar_references import triples


def test_matched_loss_respects_query_identity_and_anchor_order():
    rng = np.random.default_rng(265)
    order = triples(6)
    loss = rng.random(len(order))
    a, b = pair_losses(6, order, loss)
    pairs = list(zip(*np.triu_indices(6, 1)))
    for i, pair in enumerate(pairs):
        keep = np.array([set(r[:2]) == set(pair) for r in order])
        control = np.array([loss[order[:, 2] == j].mean() for j in order[keep, 2]])
        assert a[i] == pytest.approx((loss[keep]-control).mean())
        assert b[i] == pytest.approx(loss[keep].mean())
    np.testing.assert_allclose(a.mean(), 0., atol=1e-14)
    np.testing.assert_allclose(pair_losses(6, order[::-1], loss[::-1]), (a, b))
    with pytest.raises(ValueError):
        pair_losses(6, order[:-1], loss[:-1])


def test_pair_features_are_equivariant_and_ignore_coordinates():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(8, 8))
    pairs, z = features(x)
    assert len(pairs) == 28 and np.isfinite(z).all()
    np.testing.assert_allclose(z.mean(0), 0., atol=1e-12)
    perm = rng.permutation(8)
    changed = x[perm].copy()
    changed[:, 6:] += 50
    new, current = features(changed)
    lookup = {tuple(p): a for p, a in zip(pairs, z)}
    np.testing.assert_allclose(current, [lookup[tuple(sorted(perm[p]))] for p in new], atol=1e-12)


def test_weighted_ridge_matches_augmented_least_squares():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(8, 5))
    y = rng.normal(size=8)
    wt = rng.random(8)
    wt /= wt.sum()
    design = np.vstack([np.sqrt(wt)[:, None]*x, np.sqrt(.1)*np.eye(5)])
    target = np.r_[np.sqrt(wt)*y, np.zeros(5)]
    np.testing.assert_allclose(ridge(x, y, wt), np.linalg.lstsq(design, target, rcond=None)[0])
