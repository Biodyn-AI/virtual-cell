"""Chronological and arithmetic checks on synthetic two-hour split forecasts."""
import numpy as np
import pytest
from scripts.repeat_live_selection import METHODS,MENU,menu,fit_history,forecasts,choose,terms


def example():
    field=np.tile(np.repeat([4,7],4),12)
    hours=np.repeat(np.arange(24,48,2),8)
    z=np.random.default_rng(42).uniform(.01,.75,(len(field),10))
    z[:,:2]=[.2,.1]
    y=np.zeros(48,bool)
    y[[0,9,10]]=1
    return z,field,hours,y


def test_anchor_and_gain_identity():
    z,f,h,y=example()
    assert len(MENU)==11
    u=menu(z[:4])
    prior=z[0,0]
    recent=z[0,1]
    s=z[:4,[4,9]].mean(1)
    odds=s/(1-s)*np.sqrt(recent*(1-prior)/(prior*(1-recent)))
    np.testing.assert_allclose(u[:,0],odds/(1+odds))
    d,scale,cost=terms(u)
    np.testing.assert_allclose(d[:,0],0.)
    assert scale[0]==.01 and cost[0]==0.
    gain=((u[:,[0]]-y[:4,None])**2-(u-y[:4,None])**2).mean(0)
    np.testing.assert_allclose(2*scale*(d/scale*y[:4,None]).mean(0)-cost,gain,atol=1.e-14)


def test_missing_local_and_missing_recent_fallback():
    z,f,h,y=example()
    records=fit_history(z[:48],f[:48],h[:48],y)
    assert records[4]['events']==3 and records[7]['events']==0
    np.testing.assert_allclose(records[7]['joint'],records[4]['global'])
    np.testing.assert_allclose(records[4]['recent'],records[4]['global'])
    np.testing.assert_array_equal(records[4]['rotated'],records[7]['joint'])


def test_ties_first_and_anchored_continuous():
    z,f,h,y=example()
    z.fill(.5)
    history=fit_history(z[:48],f[:48],h[:48],y)
    q,j=choose(z[-4:],history[4])
    np.testing.assert_allclose(q,.5)
    assert np.all(q[:,-1]==.5) and j[-1]==0


def test_each_clock_and_permutation():
    z,f,h,y=example()
    records=fit_history(z[:48],f[:48],h[:48],y)
    actual,ids=forecasts(z[48:],f[48:],h[48:],records)
    assert actual.shape==(48,19) and ids.shape==(12,19)
    for t in range(36,48,2):
        subset=h==t
        part=forecasts(z[subset],f[subset],h[subset],records)[0]
        np.testing.assert_array_equal(part,actual[h[48:]==t])
    order=np.random.default_rng(13).permutation(48)
    subset=48+order
    changed=forecasts(z[subset],f[subset],h[subset],records)[0]
    np.testing.assert_allclose(changed,actual[order],atol=2.e-14,rtol=0.)


def test_hard_choices_and_continuous_gain():
    z,f,h,y=example()
    training=fit_history(z[:48],f[:48],h[:48],y)
    q,j=choose(z[-4:],training[7])
    options=menu(z[-4:])
    for k,index in enumerate(j):
        if not METHODS[k].endswith(('soft','continuous','shrunk_mix')):
            np.testing.assert_array_equal(q[:,k],options[:,index])
    d,s,c=terms(options)
    a=options[:,0]
    gain=2*a.mean()*s*training[7]['joint']-c
    assert j[-1]==np.argmax(gain.round(12))
    r=METHODS.index('selection_continuous')
    fractions=np.linspace(0,1,1001)
    brute=np.max(fractions[:,None]*(gain+(d**2).mean(0))-fractions[:,None]**2*(d**2).mean(0))
    k=j[r]
    t=np.linalg.lstsq(d[:,[k]],q[:,r]-a,rcond=None)[0][0]
    assert -.0001<=t<=1.0001 and t*gain[k]+(t-t*t)*np.mean(d[:,k]**2)>=brute-1.e-11


def test_no_event_and_bad_clocks():
    z,f,h,y=example()
    with pytest.raises(ValueError):fit_history(z[:48],f[:48],h[:48],y*False)
    with pytest.raises(ValueError):fit_history(z[:48],f[:48],h[:48]+2,y)
    records=fit_history(z[:48],f[:48],h[:48],y)
    with pytest.raises(ValueError):forecasts(z[48:],f[48:],h[48:]+2,records)
    with pytest.raises(ValueError):forecasts(z[48:],f[48:]+1,h[48:],records)
    z[1,2]=np.nan
    with pytest.raises(ValueError):menu(z)
