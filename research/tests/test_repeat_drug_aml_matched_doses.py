import numpy as np

from repeat_drug_aml_matched_doses import matching_rows


def test_a_matching_drug_and_center_can_have_different_neighbors():
    x = np.array([[.01, .1, 1, 10, 100], [.04, .2, 1, 5, 25]])
    y = np.array([[.04, .2, 1, 5, 25], [.4, .8, 1.6, 3.2, 6.4]])
    drugs = np.array(["A", "A"])
    keep = matching_rows(drugs, x, drugs, y)
    assert keep["center"].tolist() == [True, True]
    assert keep["full_grid"].tolist() == [False, True]
    assert not matching_rows(drugs, x, np.array(["B", "B"]), y)["center"].any()
