import numpy as np
from repeat_morphology_mass_score import multinomial_counts, paired_gain


def test_exact_date_bootstrap_reselects_rival_and_enumerates_all_samples():
    counts, p = multinomial_counts(2)
    assert np.isclose(p.sum(), 1) and set(map(tuple, counts)) == {
        (2, 0),
        (1, 1),
        (0, 2),
    }
    # Either individual rival looks better on its own preferred date.
    result = paired_gain(
        np.array([[0.2, 0.0, 0.8], [0.2, 0.8, 0.0]]), 0, ["nominee", "A", "B"]
    )
    assert np.isclose(result["gain"], 0.2)
    assert result["two_sided_95"][0] < 0 and result["adjusted_one_sided_lower"] < 0
