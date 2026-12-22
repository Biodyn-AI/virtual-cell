from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_duplicate_wells_in_one_date_cannot_reveal_their_own_response_to_training_priors():
    from repeat_fibroblast_respiration_fit import history_features

    f = pd.DataFrame(
        {
            "date": ["a", "a", "b", "b", "c", "c"],
            "donor": ["X"] * 6,
            "condition": ["ctrl"] * 6,
        }
    )
    g = np.array([0, 0, 1, 1, 2, 2])
    x = np.ones(6) * 50
    tr = np.arange(4)
    q = np.array([4, 5])
    y = np.array([14.0, 18.0, 30.0, 34.0, np.nan, np.nan])
    ref, query = history_features(f, g, x, y, tr, q)
    y[0:2] = 60
    new, later = history_features(f, g, x, y, tr, q)
    np.testing.assert_array_equal(ref[:2], new[:2])
    assert np.any(later != query)


def test_one_predicted_sample_is_expanded_to_each_of_its_physical_wells():
    from repeat_fibroblast_respiration_fit import median_groups

    x = np.array([[0, 20], [2, 30], [3, 80], [4, 100]])
    v, keys, inv = median_groups(x, np.array([4, 4, 8, 8]))
    np.testing.assert_allclose(v, [[1, 25], [3.5, 90]])
    np.testing.assert_array_equal(keys[inv], [4, 4, 8, 8])
