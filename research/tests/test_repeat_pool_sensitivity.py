from itertools import product

import numpy as np
import pytest

from scripts.repeat_pool_sensitivity import distribution, summarize


def test_exact_weights_match_all_ordered_resamples():
    counts, multiplicity = distribution(4)
    draws = np.array([np.bincount(z, minlength=4) for z in product(range(4), repeat=4)])
    unique, frequency = np.unique(draws, axis=0, return_counts=True)
    np.testing.assert_array_equal(counts, unique)
    np.testing.assert_array_equal(multiplicity, frequency)


def test_separate_rival_selection_and_donor_weighting():
    # Rival 1 wins A, rival 2 wins B. One vote per donor favors rival 2 in A+B.
    errors = np.array([[1.,7.,2.], [6.,1.,2.], [6.,1.,2.]])
    donor = summarize(errors, ['A','B','B'])
    assert donor['gain'] == pytest.approx(1.)
    assert donor['mass_at_or_below_zero'] == pytest.approx(.5)
    assert donor['interval97_5'] == pytest.approx([-1.,1.])
    assert donor['percent_uncertainty']['interval95'] == pytest.approx([-100.,100/3])
    assert donor['leave_one_group_gain'] == pytest.approx([-1.,-1.])
    equal = summarize(errors, ['A','B','B'], equal=True)
    assert equal['gain'] == pytest.approx(1.5)
    assert equal['interval99_375'] == pytest.approx([-1.,1.5])


def test_reject_unsupported_or_misaligned_samples():
    for n in (1, 10):
        with pytest.raises(ValueError):
            distribution(n)
    with pytest.raises(ValueError):
        summarize(np.ones((4,2)), ['one','two'])
    with pytest.raises(ValueError):
        summarize(np.array([[np.nan,1.],[1.,2.]]), ['a','b'])
