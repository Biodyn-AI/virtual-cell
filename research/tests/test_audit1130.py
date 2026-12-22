import numpy as np
from scripts.audit1130 import convex_loss, duplicate_count


def test_convex_hull_beats_all_pairs_even_when_no_single_is_best():
    bank = {str(i): np.eye(3)[[i]] for i in range(3)}
    bank['new'] = np.ones((1, 3))/3
    assert convex_loss(bank, bank['new'], np.ones(1)) < 1e-10
    bank.pop('1')
    np.testing.assert_allclose(convex_loss(bank, bank['new'], np.ones(1)), 1/3)


def test_duplicate_checks_cover_multiple_sources():
    a = np.eye(3)
    assert duplicate_count(a, a[:2]) == 2
    assert duplicate_count(a, .5*a) == 0
