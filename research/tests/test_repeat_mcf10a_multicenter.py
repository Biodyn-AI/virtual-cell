import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_mcf10a_multicenter import predict_curves, predict_interval


def test_transfer_of_curvature_is_exact_for_affine_site_difference():
    x = np.arange(7.0)
    donor = 1.0 - 0.02 * x**2
    measured = donor + 0.04 * x + 0.07
    anchors = [0, 2, 4, 6]
    q = np.array([1.0, 3.0, 5.0])
    out = predict_interval(x[anchors], measured[anchors], q, x, donor)
    assert np.allclose(out["donor_curvature"], measured[[1, 3, 5]])
    assert not np.allclose(out["local_linear"], measured[[1, 3, 5]])
    with pytest.raises(ValueError, match="bracket"):
        predict_interval(x[anchors], measured[anchors], np.array([-1.0]), x, donor)


def test_masked_query_and_external_donor_have_disjoint_physical_roles():
    anchors = pd.DataFrame(
        dict(
            site="external",
            repeat="A",
            drug="x",
            dose=[0.1, 1.0, 10.0, 100.0],
            gr=[0.9, 0.85, 0.3, -0.4],
            control=200.0,
            time0=100.0,
            source_row=range(4),
        )
    )
    queries = anchors.iloc[[1]].drop(columns="gr").assign(dose=0.5, source_row=55)
    donor = anchors.assign(site="historical", repeat="B")
    ids, methods, x = predict_curves(anchors, queries, donor)
    assert list(ids) == [55] and np.isfinite(x).all()
    assert all(len(v) == 1 and np.isfinite(v).all() for v in methods.values())
    with pytest.raises(ValueError, match="outcome"):
        predict_curves(anchors, queries.assign(count=100), donor)
    with pytest.raises(ValueError, match="donor"):
        predict_curves(anchors, queries, anchors)
