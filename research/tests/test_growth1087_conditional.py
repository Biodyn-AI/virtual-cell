import numpy as np
import torch
from scripts import growth1087_conditional as g


def test_output_initialization_and_bounds():
    p = torch.tensor([[10.,30.,50.,70.,90.],[200.,200.,200.,200.,200.]])
    z = torch.zeros((2,6))
    w = torch.tensor([.1,.2,.4,.2,.1])
    pred = g.decode(p,z,w).numpy()
    np.testing.assert_allclose(pred,[[50.]*4,[200.]*4],atol=2.e-5)
    z[:,5] = 100.
    q = g.decode(p,z,w).numpy()
    np.testing.assert_allclose(q[0],[50.,60.,55.,60.],atol=2.e-5)
    assert q.max()<=200.


def test_conditioning_keeps_inputs_local_to_one_query():
    p = np.arange(20).reshape(4,5)
    x = np.arange(32).reshape(4,8)
    w = np.ones(5)/5.
    q = g.design(x,p,w)
    assert q.shape==(4,14)
    np.testing.assert_allclose(q[1:2],g.design(x[1:2],p[1:2],w),atol=1.e-14)
