import io
from unittest.mock import patch
import numpy as np

from repeat_p21_probability import centered, issue, pinball, score, state_deciles


def test_pinball_and_centering_preserve_units_order_and_point_mass():
    q=np.tile(np.arange(1,10,dtype=float),(2,1))
    np.testing.assert_equal(centered(q)[:,4],0.)
    np.testing.assert_allclose(pinball(np.array([5.,5]),q),np.repeat(4/9,2))
    np.testing.assert_allclose(pinball(np.array([4.]),np.full((1,9),2.)),[1.])
    np.testing.assert_allclose(state_deciles(np.array([[7.,7.,7.,7.],[5.,7.,6.,8.]]),
        np.array([[.25]*4,[0.,1.,0.,0.]])),np.full((2,9),7.))


def test_native_crossings_survive_while_every_merged_distribution_is_ordered():
    n=3;grid=np.tile(np.arange(9,dtype=float),(n,1));crossed=grid.copy()
    crossed[0,:2]=[1.,0.]
    names=['blend_driven','blend_no_p53','blend_flat']+['control'+str(j) for j in range(140)]
    template=np.tile(np.arange(16,dtype=float),(n,1))
    inp=io.BytesIO()
    np.savez(inp,early=template,upstream=template,field=np.zeros(n),ids=np.arange(n),points=np.zeros((n,143)),
             names=names,states=grid[:,:4],weights=np.full((n,4),.25),chronos2_p21=crossed,
             chronos2_both=grid,chronos3_p21=grid,chronos3_both=grid)
    inp.seek(0)
    with patch('repeat_p21_probability.conditional_quantiles',return_value=(grid,0)):
        bank=issue(inp)
    np.testing.assert_equal(bank['direct'][0],crossed);np.testing.assert_equal(bank['direct'][4],grid)
    assert bank['original_crossing_counts'].tolist()==[1,0,0,0]
    assert np.min(np.diff(bank['shapes'],axis=2))>=0
    packet=io.BytesIO();np.savez(packet,**bank,target=np.array([1.,2.,3.]),observed=np.ones(n,bool));packet.seek(0)
    metrics=score(packet)
    assert metrics['methods']==1439 and metrics['observed']==3 and metrics['between_preparation_interval'] is None
