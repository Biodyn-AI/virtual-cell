import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_independent import exact_london, paired_growth, site_loss


def test_reconstruction_uses_physical_pairs_and_refuses_partial_group_as_complete():
    groups = pd.DataFrame(
        {"group_id": ["g", "h"], "physical_members": [2, 1], "count48": [19, 9]}
    )
    early = pd.DataFrame(
        {
            "group_id": ["g", "g", "h"],
            "well": ["x", "y", "z"],
            "eligible": ["1"] * 3,
            "count48": ["9", "29", "9"],
        }
    )
    late = pd.DataFrame(
        {
            "group_id": ["g", "g", "h"],
            "well": ["y", "x", "z"],
            "count72": [59, 19, np.nan],
        }
    )
    np.testing.assert_allclose(
        paired_growth(groups, early, late), [1, np.nan], equal_nan=True
    )


def test_london_enumeration_weights_each_experiment_once_then_its_states():
    frame = pd.DataFrame(
        {
            "acquisition": ["a", "a", "b", "c"],
            "plate": ["p", "p", "q", "r"],
            "drug": ["ruca"] * 4,
        }
    )
    error = np.array([[0, 1], [2, 1], [0, 2], [5, 4]], float)
    assert np.allclose(site_loss(frame, error), [2, 7 / 3])
    samples = exact_london(frame, error)
    assert samples.shape == (27, 2)
    assert np.allclose(samples.mean(0), site_loss(frame, error))
    assert np.allclose(sorted(samples[:, 0] - samples[:, 1])[:1], [-2])


def test_three_culture_sign_test_cannot_give_decisive_population_significance():
    from repeat_dense_growth_independent import sign_sensitivity

    contrasts = np.array([[1.0, 0.0], [2.0, 0.0], [9.0, 0.0]])
    report = sign_sensitivity(contrasts, ["strong", "identical"])
    assert report["comparators"]["strong"]["one_sided_p"] == 0.125
    assert report["comparators"]["identical"]["one_sided_p"] == 1
    assert report["all_rivals_p"] == 1
