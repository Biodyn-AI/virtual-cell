import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_oof_kinetics_ignore_changed_labels_in_same_validation_fold():
    from repeat_turnover_multichemistry_fit import fold_kinetics, calibration_folds

    ids = np.array(["G" + str(i) for i in range(90)])
    q = np.linspace(0.5, 0.93, len(ids))
    y = q**3.8
    groups = calibration_folds(ids)
    assert np.array_equal(groups, calibration_folds(ids[::-1])[::-1])
    local, anchor = fold_kinetics(q, y, 6, groups, 1)
    y[groups == 1] = 1.0
    local2, changed = fold_kinetics(q, y, 6, groups, 1)
    assert np.array_equal(local, local2)
    np.testing.assert_array_equal(anchor, changed)


def test_weights_use_frozen_simplex_and_have_no_missing_component():
    from repeat_turnover_multichemistry_fit import mix_weights

    y = np.linspace(0.15, 0.55, 100)
    z = np.column_stack([y + 0.15, y - 0.012, y + 0.012])
    w = mix_weights(y, z)
    assert w.sum() == pytest.approx(1) and np.allclose(20 * w, np.round(20 * w))
    assert np.mean(abs(z @ w - y)) < 0.010
    z[0, 0] = np.nan
    with pytest.raises(ValueError):
        mix_weights(y, z)
