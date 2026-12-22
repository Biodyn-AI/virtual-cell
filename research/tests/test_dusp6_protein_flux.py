import math
import pytest

from vhcell.dusp6_protein_flux import balanced_multipliers


def test_one_multiplier_at_a_time_reconciles_the_same_stock():
    high_birth, slow_free_loss = balanced_multipliers(2., 99., 1.)
    assert high_birth == 50.
    assert high_birth * 2. == 99. + 1.
    assert slow_free_loss * 99. + 1. == 2.


@pytest.mark.parametrize('rates', [(0.,2.,0.), (1.,0.,0.), (1.,2.,-1.),
                                   (1.,3.,1.), (math.nan,1.,0.), (1.,math.inf,0.)])
def test_unidentifiable_or_impossible_steady_stock(rates):
    with pytest.raises(ValueError):
        balanced_multipliers(*rates)
