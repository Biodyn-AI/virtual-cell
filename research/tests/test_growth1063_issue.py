import numpy as np
import torch
from scripts import growth1063_issue as fit


def test_derivative_keeps_history_flags_and_masks_missing_slots():
    rng = np.random.default_rng(108)
    torch.manual_seed(105)
    models = [fit.graph.Attention().double().eval() for _ in range(2)]
    q = torch.tensor(rng.normal(size=(5,16)))
    t = torch.tensor(rng.normal(size=(5,5,8,15)))
    ok = torch.tensor(rng.random((5,5,8))>.5)
    ok[3] = False
    f = fit.response(models,q,t,ok)
    assert f.shape==(5,6)
    for i,x in enumerate((0.,1.)):
        def forward(delta):
            z = t.clone()
            z[...,6:] *= x+delta
            return sum(net(q,z,ok,'full').detach().numpy() for net in models)*5
        np.testing.assert_allclose(f[:,4+i],(forward(.0001)-forward(-.0001))/.0002,
                                   rtol=0.,atol=3.e-9)
    np.testing.assert_array_equal(f[3,4:],0.)
    np.testing.assert_array_equal(f[3,:4],np.full(4,f[3,0]))


def test_null_signal_and_uniform_extrapolation():
    rng = np.random.default_rng(963)
    a,h,c = rng.normal(size=(3,5))
    signal = np.column_stack([h,h,h,h,np.zeros((5,2))])
    values = fit.compose(a,h,c,signal)
    np.testing.assert_allclose(values[:,8],c,atol=1.e-13)
    np.testing.assert_allclose(values[:,[0,1,2,3,4,5,6,7,9]],np.tile(a[:,None],9),atol=1.e-13)
