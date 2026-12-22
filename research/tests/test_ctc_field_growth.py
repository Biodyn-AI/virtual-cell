from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_transition_identity_covers_division_replacement_gap_and_entry():
    from ctc_field_growth import census

    tracks = {1: (0, 1, 0), 2: (2, 2, 1), 3: (2, 3, 1),
              4: (3, 5, 2), 5: (5, 5, 3), 6: (4, 5, 0)}
    view = census(tracks, 5)
    np.testing.assert_array_equal(view["count"], [1, 1, 2, 2, 2, 3])
    np.testing.assert_array_equal(view["division"], [0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(view["single_link"], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(view["unlinked"], [0, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(view["gapped_link"], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(view["unknown_end"], [0, 0, 0, 0, 1, 0])


def test_expectation_updates_two_daughters_per_mother_and_conditional_exit():
    from ctc_field_growth import evolve

    state = np.zeros((2, 4))
    state[0, 0] = 10
    # One half-hour: two binary divisions, two nondivision exits, three
    # external arrivals. The next expected count is 13.
    rates = np.full_like(state, .2)
    np.testing.assert_allclose(evolve(state, rates, .25, 3, 1), [13.])


def test_group_of_three_is_an_unresolved_multilink():
    from ctc_field_growth import census

    tracks = {1: (0, 0, 0), 2: (1, 1, 1), 3: (1, 1, 1), 4: (1, 1, 1)}
    obs = census(tracks, 1)
    assert obs["division"][1] == 0
    assert obs["multi_link_parents"][1] == 1
    assert obs["multi_link_children"][1] == 3
    assert obs["unknown_end"][1] == 0
