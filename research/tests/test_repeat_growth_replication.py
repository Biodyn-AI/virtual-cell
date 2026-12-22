import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replication import combine, models_for_split, roster_id


def raw(site):
    records = []
    for plate in ("p1", "p2"):
        for i in range(5):
            n = 100 + 5 * i
            records.append(
                {
                    "site": site,
                    "plate": plate,
                    "line": "Human",
                    "drug": "A",
                    "dose": float(i),
                    "well": str(i),
                    "acquisition": plate,
                    "background": "vehicle",
                    "count24": n,
                    "count48": 2 * n + i,
                    "count72": 3 * n + 2 * i,
                }
            )
    return pd.DataFrame(records)


def test_removing_query_outcomes_cannot_change_training_or_issued_features():
    old = pd.concat([raw("lab1"), raw("lab2")], ignore_index=True)
    recv = raw("fresh").drop(columns="count72")
    ids, feat, native = models_for_split(old, recv)
    assert len(set(ids)) == 10
    assert np.isnan(feat["y_query"]).all()
    assert np.isfinite(feat["train"]).all() and np.isfinite(feat["query"]).all()
    assert "gate_accelerated" in native and "kinetics_and_direct_ridge" in native
    assert np.array_equal(feat["ids"], ids)
    with pytest.raises(ValueError, match="72"):
        models_for_split(old, recv.assign(count72=1))


def test_roster_id_preserves_dose_and_unicode():
    assert (
        roster_id(("Kraków", "p", "line", "drug", 0.1))
        == '["Kraków","p","line","drug",0.1]'
    )


def test_blend_contains_both_direct_and_mechanistic_residual_candidates():
    x = {
        "gate_accelerated": np.array([2.0]),
        "tabicl/direct/median": np.array([4.0]),
        "tabdpt/residual/median": np.array([6.0]),
    }
    combine(x)
    np.testing.assert_equal(x["accelerated_and_direct_tabicl"], [3.0])
    np.testing.assert_equal(x["accelerated_and_residual_tabdpt"], [4.0])
