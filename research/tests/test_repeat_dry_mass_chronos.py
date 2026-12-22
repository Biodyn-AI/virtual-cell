from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_past_measurements_map_to_the_nominal_grid_without_using_later_mass():
    from repeat_dry_mass_chronos import regularize

    times = np.array([[0, 0.35, 1.02, 1.34, 1.93], [0, 0.66, 1.02, 1.68, 2.1]])
    raw = np.array([5.0, 8.0])[:, None] + times * np.array([0.04, -0.03])[:, None]
    expected = (
        np.array([5.0, 8.0])[:, None]
        + np.arange(5)[None, :] * 0.5 * np.array([0.04, -0.03])[:, None]
    )
    np.testing.assert_allclose(regularize(times, raw), expected, rtol=1e-13)
