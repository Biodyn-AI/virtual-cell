from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion import examples, aligned, restore, robust_ar, ou


def test_future_issue_is_excluded_and_translation_irrelevant():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(6, 7, 2))
    issue = np.arange(6) % 2
    z = {"pos": a, "issue": issue}
    h, y, q = examples(z, 0)
    b = a.copy()
    b[issue == 1] += 1000
    k, v, c = examples({"pos": b, "issue": issue}, 0)
    np.testing.assert_equal(h, k)
    np.testing.assert_equal(y, v)
    np.testing.assert_equal(q, c)
    assert h.shape == (9, 6, 2)


def test_reflection_and_rotation():
    rng = np.random.default_rng(2)
    h = rng.normal(size=(150, 6, 2))
    y = rng.normal(size=(150, 2))
    q = rng.normal(size=(16, 6, 2))
    t = np.array([[0.0, 1.0], [1.0, 0.0]])
    ah, axis = aligned(h)
    bh, bx = aligned(h @ t)
    np.testing.assert_allclose(ah, bh, atol=1e-10)
    np.testing.assert_allclose(restore(ah[:, -1], axis), h[:, -1], atol=1e-10)
    np.testing.assert_allclose(
        robust_ar(h, y, q) @ t, robust_ar(h @ t, y @ t, q @ t), atol=1e-8
    )
    np.testing.assert_allclose(
        ou(h, y, q, True) @ t, ou(h @ t, y @ t, q @ t, True), atol=1e-8
    )
