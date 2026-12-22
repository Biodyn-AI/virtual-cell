from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_umi_thinning_detection_is_exact_and_endpoints_are_physical():
    from competitive_heterogeneity_direct import observation

    counts = np.array([[0, 2], [1, 0], [3, 2]])
    obs = observation(
        counts, np.array([100.0, 100.0, 100.0]), 100.0, np.array([0.3, 0.3]), 0.5, np.random.default_rng(12)
    )
    np.testing.assert_allclose(obs[0], [(0.5 + 0.875) / 3, 0.5])
    assert np.all(obs[1] >= 0) and np.all(obs[2] <= 1.0)
