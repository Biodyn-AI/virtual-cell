import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_peptide_trees import (
    forest_arrays,
    forest_predict,
    historical_holdout,
)


def test_portable_forest_replays_every_issued_floating_point_value():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    x[:, 2] = np.round(x[:, 2], 1)
    y = (x[:, 0] > x[:, 1]) + x[:, 2]
    tree = RandomForestRegressor(n_estimators=7, max_depth=3, random_state=10).fit(x, y)
    evaluate = np.r_[x[:9], rng.normal(size=(9, 4))]
    np.testing.assert_allclose(
        forest_predict(forest_arrays(tree), evaluate),
        tree.predict(evaluate),
        atol=1e-14,
        rtol=0,
    )


def test_historical_assignment_uses_the_whole_gene_across_all_peptides():
    keys = np.array(["A", "B", "a", "C", "B"])
    a = historical_holdout(keys)
    assert a[0] == a[2] and a[1] == a[4]
    np.testing.assert_equal(a[::-1], historical_holdout(keys[::-1]))
