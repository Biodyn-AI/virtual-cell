from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_alignment import paired_linear, coral, kernel, fold_roles


def test_full_rank_cca_matches_ridge_and_rrr_is_ridge():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(90, 9))
    y = x @ rng.normal(size=(9, 5)) + rng.normal(size=(90, 5))
    held = rng.normal(size=(17, 9))
    fits = paired_linear(x, y, held, 0.08, (2, 5))
    np.testing.assert_allclose(fits["cca_5"], fits["rrr_5"], atol=1e-8)
    np.testing.assert_allclose(fits["rrr_5"], fits["ridge"], atol=1e-8)


def test_covariance_alignment_identity_and_kernel_support():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(33, 6))
    h = rng.normal(size=(4, 6))
    result = coral(x, x, h, 0.2)
    np.testing.assert_allclose(result["coral"], h, atol=1e-7)
    np.testing.assert_allclose(result["paired"], h, atol=1e-7)
    p = kernel(x, x, h, "rbf", 1.0, 0.04)
    assert p.shape == h.shape and np.isfinite(p).all()


def test_folds_are_order_invariant_and_grouped():
    ids = np.array([f"chem-{i}" for i in range(25)])
    a = fold_roles(ids)
    np.testing.assert_array_equal(a, fold_roles(ids[::-1])[::-1])
    assert len(set(a)) == 5 and np.ptp(np.bincount(a)) == 0


def test_query_compounds_do_not_change_each_others_transform_or_bandwidth():
    from repeat_painting_alignment import bank

    rng = np.random.default_rng(515)
    x = rng.normal(size=(38, 2, 6))
    y = rng.normal(size=(38, 6))
    coordinates = rng.normal(size=(38, 2))
    t = rng.normal(size=(4, 2, 6))
    tc = rng.normal(size=(4, 2))
    p = bank(x, y, coordinates, t, tc)
    expanded = bank(
        x, y, coordinates, np.concatenate([t, 100 * t]), np.concatenate([tc, 100 * tc])
    )
    for k in p:
        np.testing.assert_allclose(p[k], expanded[k][:4], atol=1e-8, rtol=1e-8)
