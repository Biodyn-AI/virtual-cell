"""Study 861. Synthetic scorer fixtures and checks against an unscreened second implementation."""
import copy
import numpy as np
import pytest
from scripts import systems_egf_rank_test as sc
from scripts import systems_egf_rank_test_replay as audit


def synthetic():
    generator = np.random.default_rng(861)
    chrom = np.array(list("123456") * 7)
    y = generator.uniform(-.4,.4,(42,3))
    y[:11,0] = np.nan
    y[24:,1] = np.nan
    p = generator.uniform(-.3,.3,(17,42,3))
    p[-1] = 0
    return y,p,chrom


def test_groups():
    names, spec, groups = sc.field()
    assert len(names)==len(spec)==425
    assert {k:len(v) for k,v in groups.items()} == dict(field=376,own_pairs=48,unrestricted=424,single=16,controls=117)
    assert set(groups["field"]).isdisjoint(groups["own_pairs"])
    assert set(groups["field"])|set(groups["own_pairs"]) == set(range(1,425))
    assert {names[i] for i in groups["controls"] if i<17}=={"860."+s for s in
        ("statistical","conventional","flat","ridge","boost","kernel","mean","median","zero")}
    assert spec[17]==(0,1,.25)
    assert names[17]=="25%:860.rank+860.linear"


def test_reassemble_requires_every_fold_once():
    _,p,c=synthetic()
    fold=np.arange(len(c))%4
    parts=[(np.flatnonzero(fold==k),p[:,fold==k]) for k in range(4)]
    sc.verify_join(p, fold, parts)
    for wrong in (parts[:-1], [parts[1],parts[0],*parts[2:]], parts[:3]+[parts[0]]):
        with pytest.raises(ValueError):
            sc.verify_join(p,fold,wrong)
    with pytest.raises(ValueError):
        sc.verify_join(p+.01,fold,parts)


def test_abs_after_mixing_and_equal_study_pool():
    y,p,c=synthetic()
    p[0]=-.5
    p[1]=.5
    names,spec,g=sc.field()
    v,n,labels=sc.totals(y,p,c,[0,1],spec)
    point=sc.points(v,n)
    np.testing.assert_allclose(point[18],np.nanmean(np.abs(y[:,:2]),axis=0).mean())
    assert point[18]<.5*(point[0]+point[1])
    assert n.sum(1).tolist()==[31,24]
    assert labels==list("123456")


def test_common_winner_and_reselection_on_omissions():
    names,spec,g=sc.field()
    v=np.ones((2,3,len(names)))
    n=np.ones((2,3))
    v[:,:,0]=.5
    v[0,:,1]=[0,0,.8]
    v[1,:,2]=[0,0,.8]
    v[:,:,3]=[.7,.7,.1]
    rows=sc.contrasts(v,n,names,g,256)
    single=next(r for r in rows if r["comparison"]=="single")
    assert single["winner"]==names[3]
    assert min(single["omissions"])<0
    assert single["rival_loss"]==pytest.approx(.5)
    assert len([r for r in rows if r["model"]=="860.transport"])==16


@pytest.mark.parametrize("role,field,new",[
    ("Weizmann","gain",0),("GSE14987","lower_97_5",0),("Weizmann","omissions",[0,1]),
    ("GSE33538","upper_97_5",-.01),("GSE53405","upper_97_5",-.01)])
def test_decision_requires_both_draw_sizes_and_both_constituents(role,field,new):
    row=dict(model="860.rank",comparison="field",gain=1,lower_97_5=.1,upper_97_5=1.,omissions=[.1,.2])
    panels={p:dict(runs={str(d):[dict(row)] for d in sc.DRAWS}) for p in sc.PANELS}
    assert sc.decisions(panels)["860.rank/field"]
    panels[role]["runs"]["65536"][0][field]=new
    assert not sc.decisions(panels)["860.rank/field"]
    del panels[role]["runs"]["65536"]
    with pytest.raises(ValueError):
        sc.decisions(panels)


@pytest.mark.parametrize("cols", [[0],[1],[2],[0,1]])
def test_complete_replay(cols):
    y,p,c=synthetic()
    names,spec,g=sc.field()
    v,n,labels=sc.totals(y,p,c,cols,spec)
    other,counts,chrom=audit.rebuild(y,p,c,cols,names)
    np.testing.assert_allclose(other,v,atol=1.e-12,rtol=0)
    np.testing.assert_array_equal(n,counts)
    assert labels==chrom
    rows=sc.contrasts(v,n,names,g,101)
    audit.review(other,counts,names,rows,101)
    bad=copy.deepcopy(rows)
    bad[0]["lower_pct_98_75"]+=.1
    with pytest.raises(ValueError):
        audit.review(other,counts,names,bad,101)
    with pytest.raises(ValueError):
        audit.review(other,counts,names,rows[:-1],101)


def test_order_tie_and_zero_denominator():
    record=sc.ranking(["a","b","z"],[.2,.2,0.],"z")
    assert [r["rank"] for r in record]==[2,3,1]
    assert all(r["gain_vs_zero_pct"] is None for r in record)


def test_synthetic_end_to_end_and_independent_replay(tmp_path,monkeypatch):
    y,p,c=synthetic()
    monkeypatch.setattr(sc,"inputs",lambda *_:(y,p,c,audit.RANK))
    monkeypatch.setattr(audit,"read",lambda *_:(y,p,c))
    sc.assess(tmp_path,"fixture")
    scores=tmp_path/"scores/comparisons.json.gz"
    audit.replay(tmp_path,"fixture",sc.digest(scores))
    assert (tmp_path/"verification.json").is_file()
    with pytest.raises(ValueError):
        audit.replay(tmp_path,"fixture","invalid")
