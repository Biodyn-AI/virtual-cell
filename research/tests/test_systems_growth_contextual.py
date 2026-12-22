import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_contextual as m


def test_exact_doses_line_collapse_and_orientation():
    # The repeated A line receives a single median. E has another dose.
    rows = pd.DataFrame(dict(pair=['AB']*7,first=list('ABAAABA'),second=list('BABB BAB'.replace(' ','')),
                             dose_a=[1.,2.,1.,1.,3.,2.,1.],dose_b=[2.,1.,2.,2.,2.,1.,2.],
                             line=list('AABCEDG')))
    raw = np.tile([[5.,8.,11.,1.],[18.,26.,35.,2.]],(7,1,1))
    raw[[1,5]] = raw[[1,5],::-1]
    fits = np.tile([5.,10.,20.],(7,1))
    extra,context,n = m.block(rows,raw,np.array([15.,25.,32.,21.,600.]),fits,np.array([10.,10.]))
    assert n.tolist()==[3,3] and context.shape==(2,60,15)
    np.testing.assert_array_equal(context[0],context[1])
    np.testing.assert_array_equal(extra[0],extra[1])
    np.testing.assert_equal(context[:,:,:12],0.)
    np.testing.assert_allclose(context[0,:3,13],[1.,2.2,1.1])
    np.testing.assert_array_equal(context[0,3:],0.)


def test_mask_pooling_and_order():
    torch.manual_seed(933)
    x,z = torch.randn(4,91),torch.randn(4,5,15)
    n = torch.tensor([2,4,0,5])
    model = m.Pool(False)
    out = model(x,z,n)
    hidden = model(x,z,torch.zeros_like(n))
    torch.testing.assert_close(out[[0,2]],hidden[[0,2]])
    changed = z.clone()
    changed[1,4] = 100.
    changed[:,:2] = z[:,:2].flip(1)
    torch.testing.assert_close(out,model(x,changed,n))
    torch.testing.assert_close(model(x,z,n),model(x,m.cycle(z,n),n),rtol=0.,atol=.2)
    torch.testing.assert_close(m.cycle(z,n)[1,:4,12:],z[1,:4,12:].roll(1,0))
    torch.testing.assert_close(m.cycle(z,n)[:,:,:12],z[:,:,:12])


def test_subset_and_three_line_minimum():
    rng = np.random.default_rng(42)
    n = np.arange(60)+1
    mask = m.subset(n,rng,True)
    assert np.all(mask.sum(1)<=n)
    assert set(mask.sum(1)[n>30])-set((n[n>30]))=={0,6,15,30}
    assert not mask[:2].any() and not np.any(mask & (np.arange(60)>=n[:,None]))


def test_activation_order_and_adjustment():
    components = np.arange(4*8).reshape(4,8)
    anchor = np.arange(4.)
    pred = m.assemble(anchor,components)
    np.testing.assert_equal(pred[:,0:2],components[:,:2])
    np.testing.assert_equal(pred[:,-1],anchor-.5)
    np.testing.assert_equal(pred[:,6],anchor+2.5)
