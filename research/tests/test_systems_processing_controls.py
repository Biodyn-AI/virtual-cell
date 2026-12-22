"""Synthetic tests for the source-only empirical controls, study 701."""
from copy import deepcopy
import numpy as np
import pytest

from scripts import systems_processing_controls as model


def fixtures(n=160):
    rng = np.random.default_rng(44)

    def nuclear(k, minutes):
        clocks = len(set(minutes)) - 1
        return dict(log2fc=rng.normal(size=(k,n,clocks)),counts=rng.uniform(size=(k,n,len(minutes))),
                    length=np.ones((k,n)),depth=np.full(len(minutes),15e6),minutes=np.array(minutes))

    x = rng.normal(size=(4,n,7))
    x[:,:,0] = 0
    packet = dict(log2fc=x,variance=x**2/10,mad=np.abs(x)/5,retained=np.full((4,n),4))
    return nuclear(4,[0,0,20,20,60,60]),nuclear(1,[0,0,20,40,60,120,240]),packet


def test_energy_is_noise_subtracted_then_clipped():
    assert model.energy(np.array([1.,2.]),np.array([.5,1.5]))==1.5
    assert model.energy(np.array([1.]),np.array([2.]))==0.
    m = np.arange(4,dtype=float)
    y = np.array([4.,-3.,np.nan,1.])
    v = np.array([3.,0.,np.nan,1.])
    np.testing.assert_array_equal(model.correct(m,y,v,1.),[1.,-3.,2.,2.])
    np.testing.assert_array_equal(model.correct(m,y,v,0.),m)


def test_timing_and_distinct_positions():
    _,_,q = fixtures()
    curves = q["log2fc"]
    curves[0,0] = np.arange(7)
    a = np.broadcast_to(np.arange(1.,7.),(160,6)).copy()
    traces = model.traces(curves,{key:a for key in ("tree","history","shrink","combine")})
    assert tuple(traces)==model.LABELS
    at = model.CLOCKS.index
    assert traces["exon"][at(10),0]==.5 and traces["exon"][at(1440),0]==6.
    assert traces["past"][at(15),0]==0. and traces["lag"][at(20),0]==0.
    assert traces["lag"][at(40),0]==traces["intron"][at(20),0]-np.median(curves[1,:,1])
    assert traces["distal"][at(20),0]==curves[3,0,1]-np.median(curves[3,:,1])
    assert traces["proximal"][at(20),0]==curves[2,0,1]-np.median(curves[2,:,1])
    assert traces["fade"][at(1440),0]==traces["late"][at(1440),0]==6./16
    assert traces["half"][at(480),0]==3.
    for values in traces.values():
        assert not values[0].any()


def test_features_observe_only_available_clocks_and_prior_exons():
    p,h,q = fixtures()
    before = model.features(p,h,q,2)
    p["log2fc"][:,:,1:] += 17
    h["log2fc"][:,:,2:] += 18
    q["log2fc"][0,:,2:] -= 50
    q["log2fc"][1:,:,3:] -= 50
    q["variance"][0,:,2:] += 1
    q["variance"][1:,:,3:] += 1
    after = model.features(p,h,q,2)
    for x,y in zip(before,after,strict=True):
        np.testing.assert_array_equal(x,y)
    q["log2fc"][0,:,1] -= 50
    plain,history,_ = model.features(p,h,q,2)
    np.testing.assert_array_equal(before[0],plain)
    assert not np.array_equal(before[1],history)


def test_no_current_exon_in_held_regressions_or_calibration():
    p,h,q = fixtures()
    g = np.arange(160)%4
    a,qa = model.learn(p,h,q,g,2,0,trees=3)
    altered = deepcopy(q)
    altered["log2fc"][0,g==1,2] += 100
    b,qb = model.learn(p,h,altered,g,2,0,trees=3)
    for key in ("tree","history"):
        np.testing.assert_array_equal(a[key][g==1],b[key][g==1])
    assert qa[1]==qb[1]
    assert not np.array_equal(a["combine"][g==1],b["combine"][g==1])
    assert max(r["path_gap"] for r in qa)<1.e-12


def test_missing_source_and_observed_zero():
    p,h,q = fixtures()
    for inputs in (p,h):
        inputs["counts"][:,0] = np.nan
        inputs["length"][:,0] = 0.
        inputs["log2fc"][:,0] = np.nan
        inputs["counts"][:,1] = 0.
        inputs["log2fc"][:,1] = 0.
    for key in ("log2fc","variance","mad"):
        q[key][:,:2] = np.nan
    q["retained"][:,:2] = 0
    plain,history,ok = model.features(p,h,q,1)
    assert not ok[0] and ok[1]
    np.testing.assert_array_equal(plain,history)
    a,_ = model.learn(p,h,q,np.arange(160)%4,1,1,trees=3)
    np.testing.assert_array_equal(a["history"],a["tree"])
    assert all(v[0]==0. for v in a.values())
    assert a["combine"][1]==a["tree"][1]
    assert a["shrink"][1]==0.


def test_reject_incomplete_or_inconsistent_summary():
    _,_,q = fixtures()
    q["omissions"] = np.repeat(q["log2fc"][...,None],3,axis=-1)
    q["control_omissions"] = q["omissions"].copy()
    q["variance"].fill(0.)
    # Repeated non-dyadic values can have a tiny roundoff variance.
    assert model.check_channels(q)<1.e-25
    q["variance"][1,0,1] = .25
    with pytest.raises(ValueError):
        model.check_channels(q)
    q["variance"].fill(0.)
    q["log2fc"][1,0,1] = np.nan
    with pytest.raises(ValueError):
        model.check_channels(q)
