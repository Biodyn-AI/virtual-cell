import numpy as np
from scripts import systems_division_mixture_limits as limits


def test_identical_experts_and_disjoint_winners():
    # Site one prefers p=0, site two p=1. The best common forecast is 1/2.
    residual = np.array([[0,1,1],[-1,0,0]],float)
    gram = np.einsum('ij,ik->ijk',residual,residual)
    for target,sign in [(.2,1),(.4,-1)]:
        note = limits.solve(gram,np.eye(2),np.full(2,target))
        assert note['lower']<=.25-target+1.e-11
        assert note['upper']>=.25-target-1.e-11
        assert sign*note['lower']>0 and sign*note['upper']>0


def test_exact_multiplicities_and_limits():
    scenarios = limits.mandatory()
    assert scenarios.shape==(128,6)
    np.testing.assert_allclose(scenarios.sum(1),1.)
    assert np.min(scenarios)>=0.
    assert np.allclose(scenarios[0],1/6)
