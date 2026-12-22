import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_hazard import baseline, fit_map


def test_uniform_rate_shift_recovers_signed_differences_in_unsampled_baselines():
    q = np.linspace(0.1, 0.98, 80)
    pred, params = fit_map(q, np.clip(1.05 * q**1.7, 0, 1) - q, q, "both")
    np.testing.assert_allclose(pred, np.clip(1.05 * q**1.7, 0, 1) - q, atol=2e-6)
    assert abs(params[1] - 1.7) < 1e-4


def test_baseline_for_each_training_gene_excludes_its_own_late_value():
    q = np.linspace(0, 1, 100)
    y = 0.2 + 0.6 * q
    train = np.arange(100) < 64
    fold = np.arange(100) % 3
    first = baseline(q, y, train, fold)
    changed = y.copy()
    changed[8] = 0.99
    changed[~train] = -10
    second = baseline(q, changed, train, fold)
    assert first[8] == second[8]
