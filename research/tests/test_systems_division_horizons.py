import numpy as np
import torch
from scripts import systems_division_horizons as h


def test_native_links_are_causal_and_do_not_mix_siblings():
    obs=[(j,j) for j in range(17)]+[(9,99),(17,100)]
    keys=[0,4,8,12,16]
    edges=[(j,j+1) for j in range(16)]+[(1,0),(8,99),(16,100)]
    expected=[1,2,-1,4,-1]
    np.testing.assert_equal(h.successors(obs,edges,2,keys),expected)
    np.testing.assert_equal(h.successors(obs[:-1],edges,2,keys),expected)
    np.testing.assert_equal(h.successors(obs,edges,4,[0,8,16]),[1,-1,-1])


def test_followup_stops_at_event_interruption_or_end_of_pilot():
    status=np.array([0,0,1,0,2,0])
    link=np.array([1,2,-1,4,-1,-1])
    y=h.targets(status,link)
    np.testing.assert_equal(y,[[0,0,1,-1],[0,1,-1,-1],[1,-1,-1,-1],
                               [0,2,-1,-1],[2,-1,-1,-1],[0,-1,-1,-1]])
    alt=h.rotate_future(y,[np.arange(len(y))])
    np.testing.assert_equal(alt[:,0],status)
    np.testing.assert_equal(alt[[2,4]],y[[2,4]])
    np.testing.assert_equal(alt[[1,3,5,0],1:],y[[0,1,3,5],1:])


def test_later_labels_have_no_effect_without_auxiliary_loss():
    out=torch.randn(4,8,dtype=torch.double,requires_grad=True)
    offsets=torch.zeros(4,dtype=torch.double)
    labels=torch.tensor([[0,1,-1,-1],[2,-1,-1,-1],[1,-1,-1,-1],[0,0,0,0]])
    first=h.loss(out,offsets,labels,'first')
    first.backward()
    assert not out.grad[:,2:].any()
    assert out.grad[2,1]==0 and out.grad[1,1]!=0
    labels[:,1:]=-1
    torch.testing.assert_close(first,h.loss(out,offsets,labels,'joint'))


def test_short_tracks_are_independent_of_padding_and_use_no_future():
    rng=np.random.default_rng(1035)
    x=np.abs(rng.normal(size=(6,30)))
    p=rng.random(6)
    raw=rng.normal(size=(6,97,2))
    n=np.arange(5,11)
    first=h.inputs(x,p,raw,n,0)
    assert first.shape==(6,45)
    raw[np.arange(97)[None,:]>=n[:,None]]=32.
    np.testing.assert_equal(h.inputs(x,p,raw,n,0),first)
    assert np.isfinite(first).all()


def test_forecast_weighting_and_neutral_change():
    ids=dict(field=np.array([0,0,1]),hour=np.array([48,48,48]))
    anchor=np.array([.1,.2,.3])
    z={k:np.zeros((3,3)) for k in h.FITS}
    z['joint'][:,0]=np.log(4.)
    pred=h.forecasts(anchor,ids,z)
    assert pred.shape==(3,11)
    np.testing.assert_allclose(pred[:,10],[2/11,.2,.3])
    np.testing.assert_allclose(pred[:,8],[4/13,.2,.3])
    np.testing.assert_allclose(pred[:,9],[.1,.2+2/11-.1,.3])


def test_sampling_is_repeatable_and_in_range():
    a=h.schedule([10,25,55],1035)
    np.testing.assert_equal(a,h.schedule([10,25,55],1035))
    assert a.shape==(900,512) and set(a.ravel())==set(range(90))

