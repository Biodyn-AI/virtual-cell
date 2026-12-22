import numpy as np
import pytest
from repeat_rna_mixture_bound import fit_shared_weights


def test_exact_complementarity_can_beat_both_independent_sources():
    p=np.array([[0.,2.],[2.,0.],[0.,4.],[4.,0.]])
    y=np.array([1.,1.,2.,2.]);site=np.array(['a','a','b','b'])
    weights,regret=fit_shared_weights(p,y,site)
    np.testing.assert_allclose(weights,[.5,.5],atol=1e-8)
    assert abs(regret+1)<1e-8


def test_opposite_leaders_can_prevent_simultaneous_improvement():
    p=np.array([[1.,3.],[1.,3.],[3.,1.],[3.,1.]])
    weights,regret=fit_shared_weights(p,np.zeros(4),np.array(['a','a','b','b']))
    np.testing.assert_allclose(weights,[.5,.5]);assert abs(regret-1)<1e-8
    with pytest.raises(ValueError):
        fit_shared_weights(p,np.full(4,np.nan),np.array(['a','a','b','b']))
