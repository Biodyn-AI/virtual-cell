import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeat_painting_history_generic as m


def test_complete_calibrators_and_nontransductive_query_targets():
    rows = np.arange(2 * 4 * 8, dtype=float).reshape(2, 4, 8)
    body = np.full((2, 4, 16), np.nan)
    body[0, :2, :8] = rows[0, :2]
    rows[0, 1] = np.nan
    inputs = {
        "ids": np.array(["A", "B", "C", "D"]),
        "anchor": np.array([1, 1, 0, 0], bool),
        "nuclei7": rows,
        "profile7": body,
        "coords7": np.zeros((2, 4, 2)),
    }
    x, y, physical, cal, query = m.site_arrays(inputs, "7")
    assert cal.tolist() == [0] and query.tolist() == [2, 3]
    np.testing.assert_array_equal(x[2], rows[:, 2].mean(0))
    assert np.isfinite(physical).all() and np.isnan(y[query]).all()
    body[0, 3, 0] = 100
    with pytest.raises(ValueError, match="Held"):
        m.site_arrays(inputs, "7")


def test_training_weights_folds_and_structural_separation():
    groups = np.array(["old"] * 9 + ["small"])
    w = m.balanced_weights(groups)
    assert w[:9].sum() == pytest.approx(w[-1])
    ids = np.array([f"CHEM{i}-ISOMER" for i in range(13)])
    folds = m.chemical_folds(ids)
    assert len(set(folds)) == 3 and np.ptp(np.bincount(folds)) <= 1
    np.testing.assert_array_equal(folds[::-1], m.chemical_folds(ids[::-1]))
    with pytest.raises(ValueError, match="connectivity"):
        m.check_separation(ids, ["CHEM4-OTHER"])


def test_memory_bounded_forest_matches_full_weighted_forest_exactly():
    from sklearn.ensemble import ExtraTreesRegressor

    rng = np.random.default_rng(108)
    x = rng.normal(size=(125, 8))
    y = rng.normal(size=(125, 7))
    q = rng.normal(size=(23, 8))
    w = rng.random(125)
    full = (
        ExtraTreesRegressor(
            n_estimators=80,
            min_samples_leaf=2,
            max_features=0.85,
            random_state=62027,
            n_jobs=1,
        )
        .fit(x, y, sample_weight=w)
        .predict(q)
    )
    np.testing.assert_array_equal(m.forest_prediction(x, y, q, w), full)
