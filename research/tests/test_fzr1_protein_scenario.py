import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from simulate_fzr1_protein import balanced_partition


def test_active_and_inactive_each_balance_without_adjusting_cyclin_kinetics():
    total, desired = 60., .00007
    k = dict(k372_1=.038,k372_2=1.,k373_1=.6,k373_2=1.,k374=.00094,k376=.00047)
    row = balanced_partition(total, desired, 5.9, k)
    a,i = row['active_nM'],row['inactive_nM']
    assert a+i == pytest.approx(total)
    assert row['loss_scale']*(a*k['k376']+i*k['k374']) == pytest.approx(desired*total)
    assert k['k372_1']*5.9*a/(k['k372_2']+a) == pytest.approx(k['k373_1']*i/(k['k373_2']+i)+row['loss_scale']*k['k374']*i)
    assert 0 < i < a < total
    assert balanced_partition(total,desired,0.,k)['inactive_nM'] == 0.
    with pytest.raises(ValueError):
        balanced_partition(-1., desired,5.9,k)
