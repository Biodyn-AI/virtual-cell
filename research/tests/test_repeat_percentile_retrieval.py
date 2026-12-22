"""Check cross-person retrieval against a direct loop on a small bank."""
import numpy as np
import pytest

from scripts.repeat_percentile_retrieval import retrieve, correct, crossfit


def test_retrieval_matches_explicit_donor_loop_and_leaves_out_recipient():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(4, 7, 24))
    raw = rng.normal(size=(4, 7, 6))
    q = rng.normal(size=(10, 24))
    expected = []
    for scale in (2, 6, 18):
        numer, denom = 0., 0.
        for person in (0, 1, 3):
            d = np.square(q[:, None] - x[person]).sum(2)
            weight = np.exp(-d/scale)
            w = weight / np.sqrt(weight.sum(1, keepdims=True))
            numer += w @ raw[person]
            denom += w.sum(1, keepdims=True)
        expected.append(numer/denom)
    actual = retrieve(q, 2, x, raw)
    np.testing.assert_allclose(actual, np.hstack(expected), rtol=0., atol=1.e-12)
    raw[2] += 1000
    x[2] = 0.
    np.testing.assert_array_equal(retrieve(q, 2, x, raw), actual)


def test_tied_and_distant_references_have_finite_weights():
    bank = np.full((3, 5, 24), 100.)
    residual = np.arange(90.).reshape(3, 5, 6)
    q = np.zeros((2, 24))
    y = residual[[0, 2]].mean((0, 1))
    np.testing.assert_allclose(retrieve(q, 1, bank, residual), np.tile(y, (2, 3)))
    with pytest.raises(ValueError):
        retrieve(q, 0, bank[:1], residual[:1])


def test_crossfit_predicts_only_held_rows_and_handles_ties():
    x = np.arange(128)[:, None] * np.ones((1, 6), int)
    y = x // 2
    seen = []
    def network(ref, measured, query):
        assert len(ref) == 96 and len(query) == 32
        assert set(ref[:, 0]).isdisjoint(query[:, 0])
        np.testing.assert_array_equal(measured, ref//2)
        seen.extend(query[:, 0])
        return np.full_like(query, .5, dtype=float)
    p, e = crossfit(x, y, network, np.random.default_rng(296))
    np.testing.assert_array_equal(np.bincount(seen), np.full(128, 4))
    np.testing.assert_array_equal(p, .5)
    np.testing.assert_allclose(e.mean(0), 0., atol=1.e-15)
    assert e[0, 0] < -.46 and e[-1, 0] > .46


def test_correction_matches_augmented_least_squares_with_offsets_removed():
    rng = np.random.default_rng(296)
    x = rng.normal(size=(3, 7, 42))
    e = rng.normal(size=(3, 7, 6))
    q = [rng.normal(size=(k, 42)) for k in (3, 4, 5)]
    p = [rng.random((len(v), 6)) for v in q]
    reference = (x-x.mean(1, keepdims=True)).reshape(-1, 42)
    w = np.linalg.lstsq(np.vstack([reference, 8*np.eye(42)]),
                       np.vstack([e.reshape(-1, 6), np.zeros((42, 6))]), rcond=None)[0]
    forecasts = correct(x, e, q, p)
    for v, base, pred in zip(q, p, forecasts, strict=True):
        expected = base + v @ w
        np.testing.assert_allclose(pred, (expected-expected.mean(0)+.5).clip(0, 1), atol=1.e-12)
