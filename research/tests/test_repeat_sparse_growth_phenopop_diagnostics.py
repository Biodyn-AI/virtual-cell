import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_phenopop_diagnostics import equivalent_range


def test_exact_two_clone_equivalence_includes_both_original_forecasts():
    d = np.array([0.0, 0.2, 1, 4])
    a = [
        0.25,
        np.log(0.6 / 0.25) / 24,
        0.96,
        0.3,
        1,
        np.log(1.1 / 0.75) / 24,
        0.99,
        2,
        1,
        4,
        1,
    ]
    b = a.copy()
    b[0], b[1], b[5] = 0.4, np.log(0.6 / 0.4) / 24, np.log(1.1 / 0.6) / 24
    bounds = equivalent_range(d, np.full(len(d), 1000.0), a)
    other = equivalent_range(d, np.full(len(d), 1000.0), b)
    np.testing.assert_allclose(bounds, other)
    assert np.all(bounds[:, 1] >= bounds[:, 0])
    assert np.max(bounds[:, 1] - bounds[:, 0]) > 200
