import numpy as np
from repeat_mass_track_loss import terminal_candidates


def detection(frame, identity, x, mass, lineage=-1):
    return [frame, frame / 10, identity, x, 20, mass, 800, lineage]


def test_two_new_neighbors_are_reported_with_separate_mass_and_lineage_evidence():
    # The previously existing nearby track must not be mistaken for a daughter.
    observations = np.asarray(
        [
            detection(10, 8, 50, 100, 8),
            detection(10, 3, 52, 48, 3),
            detection(11, 3, 52, 48, 3),
            detection(11, 9, 47, 45, 8),
            detection(11, 10, 53, 53, 8),
        ]
    )
    out = terminal_candidates(
        observations[0], observations[2:], {3: 10, 8: 10, 9: 11, 10: 11}
    )
    assert out == (2, 1, 1)


def test_three_new_neighbors_and_bad_mass_balance_are_not_counted_as_binary_splits():
    parent = np.asarray(detection(10, 8, 50, 100))
    newborn = np.asarray(
        [detection(11, 9, 51, 10), detection(11, 10, 48, 12), detection(11, 11, 45, 49)]
    )
    starts = {9: 11, 10: 11, 11: 11}
    assert terminal_candidates(parent, newborn, starts) == (3, 0, 0)
    assert terminal_candidates(parent, newborn[:2], starts) == (2, 0, 0)
