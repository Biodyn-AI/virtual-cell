import numpy as np
import pytest
from scipy.sparse import eye

from vhcell.preincubation import preincubate, add_ligand_bolus


class ConstantSecretion:
    species = ("E", "other")
    initial_state = np.array([0., 2.])
    sparsity = eye(2,format="csr")

    def __call__(self, time_s, state):
        return np.array([.1, -state[1]])


def test_preparation_passes_through_secreted_ligand_and_intact_stocks():
    rhs = ConstantSecretion()
    sol = preincubate(rhs, 3., rtol=1e-9, atol=1e-12, sample_seconds=(1.,),dense_output=True)
    assert np.array_equal(sol.t,[0,1,3])
    assert np.allclose(sol.sol(.5),[.05,2*np.exp(-.5)])
    prepared = sol.y[:,-1].copy()
    treated = add_ligand_bolus(rhs.species,prepared,"E",1.56)
    assert np.allclose(treated,[1.86,2*np.exp(-3)])
    assert np.array_equal(prepared,sol.y[:,-1])
    assert np.array_equal(rhs.initial_state,[0.,2.])
    assert np.array_equal(add_ligand_bolus(rhs.species,prepared,"E",0),prepared)


def test_bad_times_and_doses_are_rejected():
    rhs = ConstantSecretion()
    for samples in ((0.,), (4.,), (1.,1.)):
        with pytest.raises(ValueError):
            preincubate(rhs,3.,rtol=1e-7,atol=1e-12,sample_seconds=samples)
    for ligand,dose in (("E",-1),("absent",1),("E",np.nan)):
        with pytest.raises(ValueError):
            add_ligand_bolus(rhs.species,rhs.initial_state,ligand,dose)
