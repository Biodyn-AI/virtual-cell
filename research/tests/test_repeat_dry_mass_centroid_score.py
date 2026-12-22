import numpy as np
from repeat_dry_mass_centroid_score import identification_sets


def test_identification_strata_leave_unmeasured_cells_out_of_native_mass_scoring():
    author = np.array([2, 4, 0, np.nan, 8])
    centroid = np.array([2, 5, 7, np.nan, np.nan])
    same = np.array([1, 0, 0, 0, 0], bool)
    strata = identification_sets(author, centroid, same)
    assert strata["same_detection"][0].tolist() == [True, False, False, False, False]
    assert strata["centroid_only"][0].tolist() == [False, False, True, False, False]
    assert strata["discordant_both_author"][0].tolist() == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert np.array_equal(strata["discordant_both_centroid"][1][1:2], [5])
