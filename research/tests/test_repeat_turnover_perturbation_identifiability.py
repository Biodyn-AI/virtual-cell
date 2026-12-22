import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_identifiability import disjoint_covariances


def test_disjoint_cultures_recover_true_signal_and_never_repeat_the_same_culture():
    rng = np.random.default_rng(413)
    effect = rng.normal(0, 0.1, 1000)
    base = rng.normal(0.6, 0.05, 1000)
    a = base[:, None] + rng.normal(0, 0.01, (1000, 3))
    b = (base + effect)[:, None] + rng.normal(0, 0.01, (1000, 3))
    records = disjoint_covariances(a, b)
    assert len(records) == 18
    assert abs(np.median([x["covariance"] for x in records]) - np.var(effect)) < 0.001
    assert min(x["spearman"] for x in records) > 0.93
    for z in records:
        i, j, k, l = z["indices"]
        assert i != k and j != l
