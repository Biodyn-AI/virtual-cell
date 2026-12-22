import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_complex import weighted_graph
from repeat_turnover_perturbation_complexes import fold_forecasts, membership, scrambled


def test_holdout_labels_cannot_reenter_a_subunit_forecast_indirectly():
    rng = np.random.default_rng(998)
    genes = np.array([f"G{i}" for i in range(90)])
    complexes = {str(i): genes[i : i + 7].tolist() for i in range(0, 83, 4)}
    graph = weighted_graph(complexes)
    x = StandardScaler().fit_transform(rng.normal(size=(90, 5)))
    y = rng.normal(size=90) / 10
    fit = np.arange(90) % 4 != 0
    m = membership(genes, complexes)
    shuffled = scrambled(genes, graph)
    a, n = fold_forecasts(x, y, genes, fit, graph, shuffled, m)
    altered = y.copy()
    altered[~fit] = rng.normal(size=(~fit).sum()) * 20
    b, k = fold_forecasts(x, altered, genes, fit, graph, shuffled, m)
    assert np.array_equal(n, k)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    assert np.isfinite(np.stack(list(a.values()))).all()


def test_scrambled_graph_keeps_weighted_edges_and_covered_roster():
    genes = np.array([f"G{i}" for i in range(22)])
    graph = weighted_graph({str(i): genes[i : i + 3] for i in range(18)})
    out = scrambled(genes, graph)
    assert set(graph) == set(out)
    assert sorted(w for row in graph.values() for w in row.values()) == sorted(
        w for row in out.values() for w in row.values()
    )
    assert all(
        v != k and out[v][k] == w for k, row in out.items() for v, w in row.items()
    )
