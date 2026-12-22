import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from organoid_deepmeta_transfer import pathway_features, donor_target_ranks


def test_complex_requires_all_components_and_unions_the_author_pathway_features():
    mapping = {"ENSG1": ["AA"], "ENSG2": ["BB"], "ENSG3": ["CC"]}
    membership = {"AA": np.array([1, 0, 0]), "BB": np.array([0, 1, 0])}
    nodes = ["ENSG1", "ENSG1 and ENSG2", "ENSG1 and ENSG3", "ENSG3"]
    a = pathway_features(nodes, mapping, membership, {"AA", "BB"})
    assert set(a) == set(nodes[:2])
    np.testing.assert_array_equal(a[nodes[1]], [1, 1, 0])


def test_distinguishes_gene_ranking_from_donor_ranking_and_constant_reference():
    y = np.array([[0, 1, 2], [0.2, 1.4, 1.5], [0.4, 1.7, 1.2]])
    repeated = np.tile(np.array([0.0, 1.0, 2.0]), (3, 1))
    row, col = donor_target_ranks(y, repeated)
    assert row.mean() > 0 and np.all(col == 0)
    row, col = donor_target_ranks(y, y)
    np.testing.assert_allclose(row, 1)
    np.testing.assert_allclose(col, 1)


def test_expressed_nodes_without_pathway_memberships_remain_in_published_graph():
    # The author R function rowSums an nrow-by-zero frame and returns an all-zero pathway vector.
    kept = pathway_features(
        ["ENSG1"], {"ENSG1": ["CC"]}, {"AA": np.array([1, 0, 1])}, {"CC"}
    )
    np.testing.assert_array_equal(kept["ENSG1"], [0, 0, 0])


def test_within_tissue_donor_pair_accuracy_gives_ties_half_credit_and_ignores_measured_ties():
    from organoid_deepmeta_transfer import pair_accuracy

    obs = np.array([[0, 1, 0, 5], [2, 1, 2, 4], [4, 3, 5, 0]])
    pred = np.array([[0, 99, 2, 2], [1, 0, 1, 2], [4, 4, 4, 4]])
    assert pair_accuracy(obs, pred, [(0, 1)]) == 0.5
