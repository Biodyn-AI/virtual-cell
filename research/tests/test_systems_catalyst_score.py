"""Small synthetic Feng-only projection, masks, competition, uncertainty and decisions."""
import numpy as np
import pytest
from scripts import systems_catalyst_score as s


def test_generations_and_explicit_nominee():
    labels=s.NEW+[f"old{j}" for j in range(36)]
    names,spec,parts=s.field(labels)
    assert len(names)==5735 and names[0]=="catalyst"
    assert {k:len(v) for k,v in parts.items()}==dict(single=61,pair=5490,own_pairs=183,
                                                        field=5551,old=1926,new=925,cross=2700)
    assert set(parts["old"]+parts["new"]+parts["cross"])==set(parts["field"])
    assert all(0 not in spec[j][:2] for j in parts["field"])
    assert all(0 in spec[j][:2] for j in parts["own_pairs"])
    with pytest.raises(ValueError):
        s.field(labels[1:]+labels[:1])


def test_exclude_ten_minutes():
    y=np.arange(3*6*5,dtype=float).reshape(3,6,5)
    assay=dict(minutes=[2,4,8,12],site1=np.array([4,1]),site2=np.array([-1,-1]))
    p=s.project(assay,np.array([0,2,4,8,10,12]),y)
    np.testing.assert_equal(p[:,:,3],y[:,5][:,[4,1]])
    with pytest.raises(ValueError):
        s.project(assay,np.array([0,2,4,10,8,12]),y)


def test_partial_is_supported():
    valid=np.ones((8,3),bool)
    valid[0,0]=False
    valid[:,2]=False
    s.check_support(np.array([True,True,False]),valid)
    with pytest.raises(ValueError):
        s.check_support(valid.all(0),valid)


def test_runs_share_matched_mask():
    runs=np.ones((2,5,4))
    total=runs/2
    total[0,3,3]=np.nan
    runs[1,2,2]=np.nan
    main=[False,False,False,False,True]
    support=np.array([True,False,False,True,True])
    a=dict(by_run=runs,total_by_run=total,log2fc=runs.mean(0),corrected=(runs-total).mean(0),
           complete=np.isfinite(runs).all((0,2)),site1=np.array([0,1,2,3,4]),site2=-np.ones(5,int),
           total_policy=np.full(5,"all"),channel=np.arange(5),prior_gene=np.array(main),
           prior_time_target=np.array(main))
    groups=s.slices("Feng60",a,dict(supported=support),support)
    assert groups["hek.direct"][1].tolist()==[True,False,False,True,False]
    assert groups["unseen.direct"][1].tolist()==[False,True,False,False,False]
    assert groups["hek.corrected_r2"][1].tolist()==[True,False,False,False,False]
    for key in ["direct","matched","corrected","r1","r2","corrected_r1","corrected_r2","equal"]:
        h=groups["hek."+key][1]
        m=groups["unseen."+key][1]
        assert not (h&m).any()
        np.testing.assert_equal(h|m,groups["main."+key][1])


def test_strict_advantage():
    ok=dict(lower_97_5=.1,min_drop=.02,gain=.7)
    assert s.passes([ok,ok],[ok,ok])
    assert not s.passes([ok],[ok,ok])
    assert not s.passes([ok,ok],[ok,dict(ok,gain=0.)])
    assert not s.passes([ok,dict(ok,min_drop=-.0001)],[ok,ok])
    assert not s.passes([ok,dict(ok,lower_97_5=None)],[ok,ok])


def test_reselect_on_draw_and_delete():
    labels=["catalyst","fit","old0","old1"]
    names,spec=s.old.build_field(labels)
    groups=s.partition(spec,2)
    truth=np.array([[1.],[2.],[3.],[-1.]])
    genes=np.array(["A","B","B","C"])
    pred=np.stack([truth+.4,truth+.5,np.ones_like(truth),np.zeros_like(truth)])
    totals,sizes,_=s.old.metrics(truth,pred,genes,spec,False)
    scores=s.old.infer(totals,sizes,names,groups,257)
    rng=np.random.default_rng(660)
    idx=rng.integers(3,size=(257,3))
    losses=totals[idx].sum(1)/sizes[idx].sum(1)[:,None]
    for k,members in groups.items():
        diff=losses[:,members].min(1)-losses[:,0]
        np.testing.assert_allclose(scores[k]["lower_97_5"],np.quantile(diff,.0125),atol=1.e-13)
        deleted=(totals.sum(0)-totals)/(sizes.sum()-sizes)[:,None]
        np.testing.assert_allclose(scores[k]["omissions"],deleted[:,members].min(1)-deleted[:,0],atol=1.e-13)


def test_component_criterion_uses_only_scheduled_draw_counts():
    panel=[dict(panel="Feng60.main."+key,comparison=role,gain=.01,lower_97_5=.001,min_drop=.0001)
           for key in ("direct","r1","r2") for role in ("field","without_enzyme","shuffled_enzymes")]
    row=s.decisions(panel)["Feng60.main"]
    assert row["enzyme"] and not row["field"] and not row["shuffled_prior"]
    assert s.passes([panel[0]],[panel[0],panel[0]],repeat=False)
