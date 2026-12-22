"""Structural tests for the higher-order historical growth branch."""
import numpy as np
import pandas as pd
import pytest
import torch

from scripts import systems_growth_surface as surface


def sample():
    frame = pd.DataFrame(dict(line=list("aaabbbc"),pair=list("ABCABCX"),first=list("1131134"),
                          second=list("2322325"),date=list("eeffggg"),plate=list("1234567"),
                          center=np.arange(7),experiment=list("abcdefg")))
    for j in range(8):
        frame['r'+str(j)] = frame.center+100*(j+1)
    return frame


def test_separation_and_sentinels():
    frame = sample()
    surface.separate(frame[:6],frame[6:])
    for altered in (frame[6:].assign(plate='1',experiment='a'),frame[6:].assign(line='b',pair='A'),
                    frame[6:].assign(r2=0)):
        with pytest.raises(ValueError):
            surface.separate(frame[:6],altered)
    groups,sizes = surface.coding(frame,6)
    assert groups.shape==(7,5) and (groups[-1]==0).all()
    assert (groups[:-1]>0).all() and len(sizes)==4


def test_exchange_and_triple():
    torch.manual_seed(1)
    groups,sizes = surface.coding(sample(),6)
    idx = torch.tensor(groups)
    x = torch.randn(7,2,4)
    model = surface.Tensor(sizes,True)
    with torch.no_grad():
        a,b = model(idx,x)
        u,v = model(idx[:,[0,2,1,3,4]],x.flip(1))
        torch.testing.assert_close(a,u)
        torch.testing.assert_close(b,v.flip(1))
        assert torch.any(a[:-1,-1]!=0)
        assert torch.all(a[-1,1:]==0)
        model.triple = False
        reduced,_ = model(idx,x)
        assert torch.all(reduced[:,-1]==0)
        torch.testing.assert_close(a[:,:-1],reduced[:,:-1])


def test_small_fit_and_order():
    frame = sample()
    rng = np.random.default_rng(42)
    values = rng.normal(80,10,(7,2,4))
    values[:,:,3] = -6
    y = rng.normal(65,10,6)
    result = surface.train(frame,values,y,True,42,steps=6,save=(5,6),batch=8)
    np.testing.assert_array_equal(result,surface.train(frame,values,y,True,42,steps=6,save=(5,6),batch=8))
    assert result.shape==(1,12) and np.isfinite(result).all()
    swapped = frame.rename(columns={'first':'second','second':'first'})
    reverse = surface.train(swapped,values[:,::-1].copy(),y,True,42,steps=6,save=(5,6),batch=8)
    np.testing.assert_allclose(result,reverse,atol=.0001)
