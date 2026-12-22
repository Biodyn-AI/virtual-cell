import numpy as np
import pytest

from scripts import repeat_pattern_components as components
from scripts.repeat_pattern_target import BITS, product


def test_random_joint_errors_equal_the_full_brier_loss():
    rng = np.random.default_rng(42)
    joint = rng.dirichlet(np.ones(64), 100)
    actual = rng.integers(64, size=len(joint))
    for law in (joint, product(joint @ BITS)):
        by_subset = components.errors(law, actual)
        expected = np.square(law - np.eye(64)[actual]).sum(1).mean()
        assert by_subset.shape == (64,)
        assert by_subset.sum() == pytest.approx(expected)
        assert abs(by_subset[0]) < 1e-25


def test_pair_perturbation_and_exact_ties():
    # A perfect correlation of the first two bits leaves each marginal at 0.5.
    equal = BITS[:, 0] == BITS[:, 1]
    joint = np.broadcast_to(equal / 32, (32, 64))
    actual = np.nonzero(equal)[0]
    forecasts = dict.fromkeys(components.METHODS, joint)
    forecasts['recombined'] = product(joint @ BITS)
    record = components.participant(forecasts, actual)
    assert record['pair_CD4_CD8'] == pytest.approx(1/64)
    assert record['order_2'] == pytest.approx(1/64)
    assert record['total'] == pytest.approx(1/64)
    assert record['accuracy_pattern'] == pytest.approx(1/32)
    assert record['confidence_recombined'] == pytest.approx(1/64)
    assert record['accuracy_gain_recombined'] == 0
    assert len([k for k in record if k.startswith('pair_')]) == 15
    for order in (1, 3, 4, 5, 6):
        assert abs(record[f'order_{order}']) < 1e-15


def test_a_matching_marginal_is_insufficient_without_factorization():
    law = np.eye(64)[[0, 63]].mean(0)[None, :]
    forecasts = dict.fromkeys(components.METHODS, law)
    with pytest.raises(ValueError, match='product'):
        components.participant(forecasts, np.array([63]))


def test_contrasts_and_sampling_keep_people_paired():
    summary = components.intervals([dict(x=0., y=1.), dict(x=1., y=0.)])
    assert summary['x']['mean'] == .5
    assert summary['y']['interval97_5'] == [0., 1.]
    with pytest.raises(ValueError, match='participant'):
        components.intervals([dict(x=0., y=1.), dict(x=2.)])
