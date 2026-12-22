import numpy as np
import torch
from scripts import growth1078_replay as check


def test_derivative_check_uses_distinct_historical_inputs():
    class Cube:
        def __call__(self,q,records,keep,mode):
            return ((records[...,6:]**3).sum(3)*keep).sum((1,2))
    p = dict(query=np.zeros((1,16)),indices=np.array([[[0,-1]]]),donor=np.ones((1,15)))
    e = np.full((1,9),.2)
    a = check.secants([Cube()],p,e)
    np.testing.assert_allclose(a,[[.72,90.,8.64,216.]],atol=1.e-6,rtol=0.)


def test_separate_matrix_replay_works_with_single_and_missing_neighbors():
    x = np.arange(32,dtype=float).reshape(2,16)
    donor = np.zeros((2,15))
    donor[0,6:] = 3.
    donor[1,6:] = -1.
    packet = dict(query=x,donor=donor,indices=np.array([[[-1,-1],[0,-1]],[[0,1],[1,-1]]]))
    design = check.rebuild(packet,np.zeros((2,9)),np.zeros((2,9)))
    np.testing.assert_array_equal(design[0,25:],np.r_[np.zeros(5),1.,3.,0.,3.,3.])
    np.testing.assert_allclose(design[1,25:30],[1.,1.,2.,1.,1.],atol=1.e-10)


def test_torch_replay_outputs_average_both_orientations():
    model = check.fit.train.fresh(102)
    x = np.random.default_rng(16).normal(size=(250,6))
    with torch.no_grad():
        expected = model(torch.tensor(x,dtype=torch.float32),1).numpy()
    np.testing.assert_allclose(check.network(model,x,1),expected,rtol=0.,atol=1.e-6)
