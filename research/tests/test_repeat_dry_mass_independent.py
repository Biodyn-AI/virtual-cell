from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_independent_assay_means_are_balanced_across_wells_and_lineages():
    from repeat_dry_mass_independent import assay_means

    f = pd.DataFrame(
        {
            "acquisition": ["d1"] * 4 + ["d2"],
            "well": ["a", "a", "a", "b", "a"],
            "lineage": ["x", "x", "y", "u", "z"],
        }
    )
    x = np.array([[0, 2], [4, 2], [6, 4], [12, 7], [9, 1]])
    dates, value = assay_means(f, x)
    assert dates == ["d1", "d2"]
    np.testing.assert_array_equal(value, [[8, 5], [9, 1]])


def test_date_distribution_reselects_the_best_non_nominee_in_every_draw():
    from repeat_dry_mass_independent import date_interval

    bounds = date_interval(np.array([[1.0, 0.0, 6.0], [1.0, 6.0, 0.0]]), 0, 0.01)
    assert bounds == [-1.0, -1.0, 2.0]
