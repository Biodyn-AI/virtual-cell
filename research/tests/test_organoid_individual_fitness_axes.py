from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_individual_fitness_axes import axis_residual,fit_axes


def test_removing_development_axes_erases_known_profile_but_keeps_orthogonal_signal():
    pattern=np.array([1.,-1.,0.]);other=np.array([1.,1.,-2.])
    train=np.array([[0,0,0],[1,1,1],[3,3,3]],float)+np.arange(3)[:,None]*pattern
    basis=fit_axes(train,np.repeat('x',3))
    incoming=np.array([13+pattern+other,-3-2*pattern+other])
    np.testing.assert_allclose(axis_residual(incoming,basis[:1]),np.tile(other,(2,1)),atol=1e-12)
