"""Study 785 synthetic checks. Do not load any historical forecast packet."""
import numpy as np
import pytest
from scripts import systems_profile_shape_test as sc


def test_frozen_roster_and_control_sets():
    prior = [str(i) for i in range(102)]+sc.local.NEW+sc.distal.NEW+sc.basis.NEW
    labels,spec,g = sc.field(prior+sc.NEW)
    assert len(labels)==len(spec)==len(set(labels))==51245
    assert {k:len(v) for k,v in g.items()}==dict(field=50692,single=184,unrestricted=51244,
        own_pairs=552,historical=46376,through750=35960,new=4316,current=10045,
        profiles=1247,shapes=92,controls=852,matched=51,prior_controls=715,prior_matched=22)
    assert set(g["unrestricted"])==set(g["field"])|set(g["own_pairs"])
    assert set(g["historical"])|set(g["new"])==set(g["field"])
    assert [labels[i] for i in g["historical"]]==sc.basis.field(prior)[0]
    assert set(g["prior_matched"])<set(g["matched"])<set(g["controls"])
    assert set(g["prior_controls"])<set(g["controls"])
    assert {"784.shape_kernel","784.shape_linear","776.basis_conventional"}<={labels[i] for i in g["matched"]}
    assert "784.shape_net" not in {labels[i] for i in g["controls"]}
    assert all(176 not in spec[i][:2] for i in g["field"])
    assert labels[176]==sc.NOMINEE and labels[181]==sc.NET
    with pytest.raises(ValueError):
        sc.field(prior+sc.NEW[::-1])


def test_group_reselection_and_comparison_with_every_standalone():
    names=sc.NEW
    rows=len(names)
    x=np.full((1,3,rows),8.)
    x[0,:,0]=3.
    x[0,:,1]=[1.,4.,5.]
    x[0,:,2]=[9.,1.,1.]
    comparisons=sc.contrasts(x,np.ones((1,3)),names,names,{"field":np.arange(1,rows)},500)
    row=next(r for r in comparisons if r["comparison"]=="field")
    np.testing.assert_allclose(row["omissions"],[-2.,0.,-.5])
    assert len([r for r in comparisons if r["model"]==sc.NET])==rows-1
    assert not sc.repeat([dict(model=sc.NET,comparison="field",gain=1.)])


def test_comparison_schedules_and_joint_check():
    for k in ("current","profiles","shapes","field","unrestricted"):
        assert sc.repeat([dict(model=sc.NOMINEE,comparison=k,gain=.01)])
    for k in ("historical","new","matched","controls","single"):
        assert not sc.repeat([dict(model=sc.NOMINEE,comparison=k,gain=.01)])
    row=dict(model=sc.NOMINEE,comparison="field",gain=.01,omissions=[.01,.02],lower_97_5=.001)
    assert not sc.repeat([dict(row,gain=0.)])
    panel={"runs":{"16384":[row],"65536":[dict(row,omissions=[.01,0.])]}}
    assert not sc.passes(panel)[sc.NOMINEE+"/field"]
    panel["runs"].pop("65536")
    assert sc.passes(panel)[sc.NOMINEE+"/field"]


def test_prior_totals_and_clock_filter():
    previous=np.arange(60.).reshape(2,5,6)
    indices=np.array([0,1,3,7,9,10])
    new=np.zeros((2,5,11))
    new[:,:,indices]=previous
    sc.match_previous(previous,new,indices,False)
    new[0,0,-1]+=1.e-12
    sc.match_previous(previous,new,indices,True)
    with pytest.raises(AssertionError):
        sc.match_previous(previous,new,indices,False)
    new[0,0,-1]+=.001
    with pytest.raises(AssertionError):
        sc.match_previous(previous,new,indices,True)
    series=np.array(["A","A","B"])
    minutes=np.array([1440,2880,1440])
    assert [x.tolist() for x in sc.columns(series,minutes,["A","B"],True)]==[[0],[2]]
    assert [x.tolist() for x in sc.columns(series,minutes,["A","B"],False)]==[[0,1],[2]]
    with pytest.raises(ValueError):
        sc.columns(series,np.array([1440,1440,1440]),["A"],True)


def test_parent_dependencies_and_repeated_pairs():
    seen={}
    sc.parents("join",{k:k for k in "0123"},seen)
    sc.parents("0",{"01":"a","02":"b","03":"c"},seen)
    sc.parents("1",{"01":"a","12":"d","13":"e"},seen)
    with pytest.raises(ValueError):
        sc.parents("2",{"02":"x","12":"d","23":"f"},seen)
    with pytest.raises(ValueError):
        sc.parents("3",{"03":"c","13":"e"},seen)
    with pytest.raises(ValueError):
        sc.parents("23",{"01":"a"},seen)
