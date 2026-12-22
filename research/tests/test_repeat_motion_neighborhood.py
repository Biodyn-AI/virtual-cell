import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion_neighborhood import design_block, fit_scalar, neighbor_vectors


def test_neighbors_exclude_self_other_movies_and_future():
    pos = np.array(
        [
            [[0.0, 0.0], [1, 0], [2.0, 0], [3, 0], [40, 0]],
            [[6.0, 0], [8, 0], [10, 0], [12, 0], [1000, 0]],
            [[0.0, 0], [100, 0], [200, 0], [300, 0], [400, 0]],
        ]
    )
    movie = np.array(["a", "a", "b"])
    x = neighbor_vectors(pos, movie, 3, 40)
    np.testing.assert_allclose(x[:, 0], [[2, 0], [1, 0], [0, 0]])
    pos[:, -1] = np.inf
    np.testing.assert_allclose(neighbor_vectors(pos, movie, 3, 40), x)


def test_reflection_rotation_and_translation_transform_all_motion_vectors():
    rng = np.random.default_rng(42)
    positions = rng.normal(size=(8, 7, 2)).cumsum(1)
    movies = np.array(["p"] * 8)
    matrix = np.array([[0.0, -1.0], [-1.0, 0.0]])
    features = design_block(positions, movies, 6)
    transformed = design_block(positions @ matrix + [300, 500], movies, 6)
    np.testing.assert_allclose(transformed, features @ matrix, atol=1e-10)


def test_rotation_invariant_fit_transports_a_known_shared_velocity():
    rng = np.random.default_rng(42)
    v = rng.normal(size=(100, 3, 2))
    y = 2 * v[:, 1]
    result = fit_scalar(v, y, v, penalty=0)
    np.testing.assert_allclose(result, y, atol=1e-8)
