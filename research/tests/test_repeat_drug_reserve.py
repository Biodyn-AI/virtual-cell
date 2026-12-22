from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_drug_reserve import source_links


def test_relevance_requires_another_source_assay_and_never_uses_held_rows():
    rng = np.random.default_rng(42)
    n = 120
    signal = rng.normal(size=n)
    x = rng.normal(size=(n, 4, 3))
    x[:, 0, :] = signal[:, None] + 0.01 * rng.normal(size=(n, 3))
    x[:, 1, :] = signal[:, None] + 0.04 * rng.normal(size=(n, 3))
    x[:, 2, :] = rng.normal(size=(n, 3))
    train = np.arange(n) < 80
    scores = source_links(x, np.array([0]), train)
    assert scores.shape == (1, 4, 3)
    assert np.min(scores[0, 1]) > 0.8
    changed = x.copy()
    changed[~train] = 1e8
    np.testing.assert_array_equal(source_links(changed, np.array([0]), train), scores)
