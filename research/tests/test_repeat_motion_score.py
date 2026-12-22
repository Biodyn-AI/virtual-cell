from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion_score import assess
from repeat_motion import NOMINEE


def test_full_vector_error_and_equal_movie_weight():
    targets = np.zeros((4, 2))
    names = [NOMINEE, "alt"]
    estimates = np.zeros((4, 2, 2))
    estimates[:3, 0, 0] = 1
    estimates[3, 0] = [0, 3]
    estimates[:, 1] = [3, 4]
    groups = dict(
        movie=np.array(["a", "a", "a", "b"]),
        family=np.array(["1", "2", "3", "4"]),
        track=np.array(["1", "2", "3", "4"]),
        well=np.array(["a", "a", "a", "b"]),
        issue=np.zeros(4, int),
    )
    r = assess(names, estimates, targets, groups, 200)
    assert r["mae"] == 2 and r["best_mae"] == 5 and r["gain"] == 3 and r["rank"] == 1


def test_repeated_fields_cluster_by_culture_without_changing_primary_weight():
    from repeat_motion_score import cluster_draws

    # The first culture contributes two movies to the movie-weighted primary endpoint.
    loss = np.array([[1.0], [3.0], [5.0], [10.0]])
    movie = np.array(["a", "a", "b", "c"])
    culture = np.array(["run1", "run1", "run1", "run2"])
    draws = cluster_draws(loss, movie, culture, 1000)
    np.testing.assert_allclose(np.unique(draws[:, 0]), [3.5, 17 / 3, 10.0])


def test_reference_lineages_never_supply_query_calibration():
    from repeat_motion import examples, reference_families

    families = np.array([f"family-{i}" for i in range(32)])
    values = np.repeat((np.arange(32) + 1)[:, None, None], 6, axis=1)
    pos = np.concatenate(
        (np.zeros((32, 1, 2)), np.cumsum(np.repeat(values, 2, axis=2), 1)), 1
    )
    h, y, q = examples(dict(pos=pos, family=families, issue=np.zeros(32, int)), 0, True)
    ref = reference_families(families)
    np.testing.assert_array_equal(np.unique(y[:, 0]), np.flatnonzero(ref) + 1)
    np.testing.assert_array_equal(q[:, 0, 0], np.flatnonzero(~ref) + 1)
    assert set(h[:, -1, 0]).isdisjoint(q[:, 0, 0])
