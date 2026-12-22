from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_pathway_kernel_is_symmetric_and_gives_overlap_only_for_shared_pathways():
    from competitive_pathway import pathway_similarity
    from scipy.sparse import csr_matrix

    memberships = csr_matrix([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    matrix = pathway_similarity(memberships, [0, 1, 2, 3])
    np.testing.assert_allclose(matrix, matrix.T)
    assert 0 < matrix[0, 1] < 1 and matrix[0, 2] == 0 and matrix[3, 3] == 0


def test_no_donor_kernel_predicts_the_receiving_training_mean_for_zero_similarity():
    from competitive_pathway import ridge_weights

    np.testing.assert_allclose(ridge_weights(np.zeros((4, 4)), [0, 1, 2], [3], 1.0), np.full((1, 3), 1 / 3))


def test_pathway_projection_matches_sample_space_ridge():
    from scipy.sparse import csr_matrix
    from predict_competitive_pathway import fit_map, project
    from competitive_pathway import ridge_weights

    x = csr_matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    y = np.array([[0.1, 2.0], [0.4, 3.0], [-0.2, 1.0]])
    fit = fit_map(x, [0, 1, 2], y, 0.1, 1.0)
    full = x.toarray()
    full /= np.maximum(1.0e-12, np.linalg.norm(full, axis=1, keepdims=True))
    weights = ridge_weights(full @ full.T, [0, 1, 2], [2], 1.0)
    estimate = y.mean(axis=0) + 0.1 * (weights @ (y - y.mean(axis=0)))[0]
    np.testing.assert_allclose(project(x, fit, 2), estimate, atol=1.0e-7)
