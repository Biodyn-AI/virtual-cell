import sys
from pathlib import Path

import numpy as np
from scipy.integrate import dblquad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass import conditional_change, estimate_dynamics, integrated_covariance


def test_integrated_growth_covariance_agrees_with_direct_integration_at_unequal_clocks():
    clocks = np.array([0.0, 0.6, 2.1, 4.0])
    cov = integrated_covariance(clocks, 1.3)
    v = dblquad(
        lambda s, t: np.exp(-abs(t - s) / 1.3), 0, 2.1, lambda t: 0, lambda t: 4.0
    )[0]
    assert np.isclose(cov[2, 3], v, rtol=2e-6)
    assert np.linalg.eigvalsh(cov).min() > -1e-10


def test_measurement_only_model_denoises_last_reading_and_preserves_a_known_drift():
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    m = 7 + 0.1 * t + np.array([0.02, -0.02, 0.0, 0.0, 0.05])
    v = conditional_change(t, m, 4.0, 0.1, 2.0, [0.0, 0.0, 0.04])
    assert np.isclose(v, np.mean(m - 0.1 * t) + 0.4 - m[-1])
    assert np.isclose(conditional_change(t, m + 3, 4.0, 0.1, 2.0, [0.0, 0.0, 0.04]), v)


def test_noiseless_individual_growth_keeps_its_own_slope_with_irregular_clocks():
    t = np.array([0.0, 0.52, 0.98, 1.49, 2.04])
    m = 6 + 0.045 * t
    assert np.isclose(
        conditional_change(t, m, 4.0, 0.01, 2.0, [0.02, 0.0, 1e-12]),
        (4 - t[-1]) * 0.045,
    )


def test_estimated_variances_are_nonnegative_and_do_not_need_late_measurements():
    rng = np.random.default_rng(42)
    t = np.tile([0.0, 0.5, 1.0, 1.5, 2.0], (700, 1))
    v = rng.normal(0.03, 0.012, (len(t), 1))
    x = 8 + v * t + rng.normal(0, 0.01, t.shape)
    fit = estimate_dynamics(t, x)
    assert abs(fit["mean_velocity"] - 0.03) < 0.003
    assert 0.004 < np.sqrt(fit["variance"][2]) < 0.018
    assert min(fit["variance"]) >= 0
