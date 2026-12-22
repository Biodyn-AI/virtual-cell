import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_complex import weighted_graph, partner_summary, crossfit_graph


def test_overlapping_complexes_and_no_self():
    graph = weighted_graph({"1": ["A", "B", "C"], "2": ["A", "B"]})
    assert graph["A"] == {"B": 1.5, "C": 0.5}
    stats = partner_summary(
        np.array(["A", "B", "C", "D"]),
        graph,
        {"A": np.array([100.0]), "B": np.array([1.0]), "C": np.array([3.0])},
        1,
    )
    assert np.isclose(stats[0, 0], 1.5) and stats[0, 1] == 2 and stats[3, 1] == 0


def test_held_outcomes_cannot_influence_any_feature_or_own_anchor_features():
    genes = np.array(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"])
    x = np.arange(len(genes) * 2).reshape(-1, 2) / 20
    y = x[:, 0] ** 2
    anchor = np.arange(len(genes)) < 9
    graph = weighted_graph({"all": genes})
    v = crossfit_graph(x, y, genes, genes, anchor, graph)
    changed = y.copy()
    changed[~anchor] = np.pi
    np.testing.assert_allclose(
        v, crossfit_graph(x, changed, genes, genes, anchor, graph), equal_nan=True
    )
    changed[0] = 100.0
    np.testing.assert_allclose(
        v[0], crossfit_graph(x, changed, genes, genes, anchor, graph)[0], equal_nan=True
    )
