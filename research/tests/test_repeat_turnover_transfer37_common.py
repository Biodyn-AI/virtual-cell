import numpy as np
import pytest

from repeat_turnover_transfer37_common import early_roster, matched_observation


def test_common_roster_is_defined_only_by_early_held_gene_identities():
    a = dict(ids=np.array(['a', 'b', 'c']), gene=np.array(['a', 'b', 'c']),
             anchor=np.array([0, 0, 1], bool), early=np.array([[1, 1, 1], [1, np.nan, 1], [1, 1, 1]]))
    b = dict(ids=np.array(['b', 'c', 'a']), gene=np.array(['b', 'c', 'a']),
             anchor=np.array([0, 0, 0], bool), early=np.ones((3, 3)))
    assert early_roster(a, b) == {'all_early': ['a', 'b'], 'complete_early': ['a']}
    b['gene'][0] = 'a'
    with pytest.raises(ValueError):
        early_roster(a, b)


def test_joint_endpoint_support_requires_real_measurements_in_each_laboratory():
    a = np.array([[1, 1, np.nan], [1, 2, 3], [1, 2, 3]])
    b = np.array([[1, 2, 3], [3, 2, 1], [np.nan, np.nan, np.nan]])
    some, every = matched_observation(a, b)
    np.testing.assert_equal(some, [True, True, False])
    np.testing.assert_equal(every, [False, True, False])
