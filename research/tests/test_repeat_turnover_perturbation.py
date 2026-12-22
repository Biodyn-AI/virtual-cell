import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation import kinetic_bank, pair_rows, stable_projection


def test_joint_landmark_retains_unmeasured_queries_and_rejects_mixed_gene_roles():
    a = {"ids": np.array(["T", "A", "B"]), "anchor": np.array([False, True, False])}
    b = {"ids": np.array(["A", "T", "D"]), "anchor": np.array([True, False, True])}
    ids, role, i, j = pair_rows(a, b)
    assert ids.tolist() == ["A", "T"]
    assert role.tolist() == [True, False]
    np.testing.assert_array_equal(a["ids"][i], b["ids"][j])
    b["anchor"][1] = True
    with pytest.raises(ValueError):
        pair_rows(a, b)


def test_common_stable_pool_has_physical_limits_and_kinetic_fit_uses_only_calibrators():
    q = np.array([0.0, 0.6, 1.0])
    np.testing.assert_array_equal(stable_projection(q, np.zeros(3)), q**4)
    np.testing.assert_array_equal(stable_projection(q, q), q)
    rng = np.random.default_rng(413)
    early = rng.uniform(0.5, 0.95, (100, 2, 3))
    early[::4, 0, 1:] = np.nan
    mid = np.nanmedian(early, axis=2)
    y = mid**4
    anchor = np.arange(100) < 70
    y[~anchor] = np.nan
    bank, pars = kinetic_bank(early, y, anchor)
    assert pars["stable_multiplier"] == 0
    assert np.isfinite(np.stack(list(bank.values()))).all()
    assert np.min(np.stack(list(bank.values()))) >= -1
    assert np.max(np.stack(list(bank.values()))) <= 1
    y[~anchor] = 0.4
    with pytest.raises(ValueError, match="held"):
        kinetic_bank(early, y, anchor)


def test_absolute_training_feature_excludes_same_gene_and_all_held_outcomes():
    from repeat_turnover_perturbation import arm_reference

    rng = np.random.default_rng(42)
    ids = np.array([f"G{i}" for i in range(90)])
    anchor = np.arange(90) < 70
    y = rng.normal(0.6, 0.1, len(ids))
    y[~anchor] = np.nan
    arm = {"ids": ids, "anchor": anchor, "y": y, "X": rng.normal(size=(90, 8))}
    before = arm_reference(arm)
    changed = y.copy()
    changed[8] = 60.0
    after = arm_reference({**arm, "y": changed})
    assert before[8] == after[8]
    changed = y.copy()
    changed[~anchor] = -100
    np.testing.assert_array_equal(before, arm_reference({**arm, "y": changed}))
