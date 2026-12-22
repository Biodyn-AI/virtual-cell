from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_migration_data import landmarks
from repeat_migration import geometry


def test_missing_future_does_not_change_issue_or_features():
    frames = np.arange(1, 14)
    measured = np.arange(len(frames) * 10, dtype=float).reshape(-1, 10)
    starts = list(landmarks(frames, measured, False))
    later = measured.copy()
    later[7:] = np.nan
    altered = list(landmarks(frames, later, False))
    assert starts[0][0] == altered[0][0] == 6 and len(starts) == 1
    np.testing.assert_array_equal(starts[0][1], altered[0][1])


def test_geometry_is_translation_invariant_and_vector_terms_rotate():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 7, 10))
    x[:, :, 4:] = abs(x[:, :, 4:]) + 1
    v, g, *_ = geometry(x, np.ones(12))
    rot = np.array([[0, -1], [1, 0.0]])
    x[:, :, :2] = x[:, :, :2] @ rot + 20
    x[:, :, 2:4] = x[:, :, 2:4] @ rot + 20
    vr, gr, *_ = geometry(x, np.ones(12))
    np.testing.assert_allclose(v @ rot, vr, atol=2e-10)
    np.testing.assert_allclose(g, gr, atol=2e-10)
