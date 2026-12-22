"""Synthetic tests for the study 736 historical timing experiment."""
from io import StringIO
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts import systems_external_timing as ext


def test_stable_and_disambiguated_coding_identity():
    records = [dict(symbol=g, ensembl_gene_id=i, status="Approved")
               for g,i in [("A","ID1"),("B","ID2"),("B2","ID2"),("old","ID3")]]
    mapping=ext.identities(np.array(["A","B","C"]),np.array(["ID1","ID2","ID3"]),records)
    assert mapping=={"ID1":0}
    assert ext.unique(["ID1.1","ID1.2","ID4","ID5.3"])=={"ID4":2,"ID5":3}


def test_adjacent_hartmann_controls_and_duplicate_rows():
    header=["","gene_name","chr"]
    row=["ID1.1","A","2"]
    for dose in ("low","high"):
        for t in (45,90,*ext.CLOCK):
            for r in range(1,4):
                header.extend((f"rpkm_ctrl_0000_R{r}",f"rpkm_{dose}_{t:04d}_R{r}"))
                row.extend([str(t),str((t+.1)*2.-.1)])
    header.append("ensemblID")
    row.append("ID1")
    text=",".join(header)+"\n"+",".join(row)+"\n"
    high,low=ext.hartmann(StringIO(text),{"ID1":0},2)
    assert high.shape==(2,3,4)
    np.testing.assert_allclose(high[0],1.)
    np.testing.assert_equal(high,low)
    assert np.isnan(low[1]).all()
    duplicate=ext.hartmann(StringIO(text+",".join(row)+"\n"),{"ID1":0},2)
    assert np.isnan(duplicate[0]).all()
    with pytest.raises(ValueError):
        ext.hartmann(StringIO(text.replace("rpkm_ctrl_0000_R1","bad")),{"ID1":0},2)


def test_freiburg_no_unregistered_times_and_separate_references():
    records=[(r,t) for r in (1,2) for t in (0,*ext.CLOCK,2880,4320)]+[(3,0),(3,1440)]
    keys=[f"source{i}" for i in range(len(records))]
    mapping={k:dict(block=r,minute=t) for k,(r,t) in zip(keys,records)}
    rows=["\t".join(keys)]
    for j in range(4):
        fields=[str((j+1)*20*(1+(t>0)*(r==1))) if r<3 and t<=1440 else "forbidden"
                for r,t in records]
        if j==3:
            fields[0]="1"
        rows.append("\t".join([f"ID{j}",*fields]))
    ids={f"ID{i}":i for i in range(4)}
    actual=ext.freiburg(StringIO("\n".join(rows)),mapping,ids,4)
    assert actual.shape==(4,2,4)
    np.testing.assert_allclose(actual[:3],0.,atol=1.e-14)
    assert np.isnan(actual[3]).all()


def test_shared_reference_bias_and_clean_cross_lab_moments():
    a=np.array([[[1.,2.,3.,4.],[1.,2.,3.,4.]],[[5.,5.,5.,5.],[-5.,-5.,-5.,-5.]]])
    b=np.array([[[.5,1.,1.5,2.],[.5,1.,1.5,2.]],[[0.,0.,0.,0.],[0.,0.,0.,0.]]])
    x,d,_=ext.products([a,b])
    np.testing.assert_equal(d,[8.,0.])
    np.testing.assert_equal(x,[[2.,4.,6.],[0.,0.,0.]])
    assert ext.products([a])[1][1]==-25.
    assert ext.products([a],True)[1][1]==25.
    assert ext.products([a,b],True)[1][1]==12.5


def test_held_replicate_is_excluded_from_all_its_features():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(80,3,4))
    x,y=ext.split(a,1)
    a[:,1,:]+=3.
    xx,yy=ext.split(a,1)
    np.testing.assert_equal(x,xx)
    assert np.all(y!=yy)


def test_shared_and_gene_effects_obey_context_and_coverage():
    i=np.arange(80)
    chrom=(i%2).astype(str)
    shape=np.array([.15,.35,.7,1.])
    donor=np.tile(shape,(80,2,1))
    donor[0,:,:3]=1.
    donor[-1]=np.nan
    gene=np.zeros(80,int)
    out,diagnostic=ext.context([donor,donor],np.ones(80),gene,chrom)
    assert diagnostic["supported"]==79 and diagnostic["cosine"]==pytest.approx(1.)
    assert out["context"][0,0]>out["shared"][0,0]
    np.testing.assert_equal(out["context"][-1],out["shared"][-1])
    other,_=ext.context([donor,donor],-np.ones(80),gene,chrom)
    np.testing.assert_equal(other["context"],other["shared"])
    np.testing.assert_allclose(other["no_context"],out["no_context"])
    assert np.max(abs(out["context"]))<=1.5


def test_readout_against_ode_for_variable_rna_and_age():
    t=np.array([0,*ext.CLOCK])
    y=np.array([[.2,-.4,.1,.7],[.3,.8,.2,-.8],[0.,0.,0.,0.]])
    minutes=np.array([230.,1440.,100000.])
    fold=np.exp2(np.column_stack([np.zeros(3),y]))
    actual=ext.accumulate(fold,minutes)
    current=np.ones(3)
    for j,(a,b) in enumerate(zip(t[:-1],t[1:])):
        def ode(s,x):
            u=(s-a)/(b-a)
            return np.log(2.)/minutes*((1-u)*fold[:,j]+u*fold[:,j+1]-x)
        current=solve_ivp(ode,[a,b],current,method="DOP853",rtol=1.e-12,atol=1.e-14).y[:,-1]
    np.testing.assert_allclose(actual,current,rtol=0.,atol=1.e-11)


def test_masks_and_raw_endpoint_identity():
    n=256
    rna=np.sin(np.arange(n)/9.)
    rna[:3]=np.nan
    timing={"context":np.full((n,3),.25)}
    loc=np.full(n,np.log2(1440.))
    forecasts,_=ext.translate(timing,rna,np.ones(n,bool),loc,np.zeros(n))
    for value in forecasts.values():
        assert value.shape==(n,) and np.all(value[:3]==0.) and np.isfinite(value).all()
    np.testing.assert_equal(forecasts["raw"],np.nan_to_num(rna))
    np.testing.assert_allclose(forecasts["constant"],forecasts["context"],atol=1.e-14)


def test_disjoint_replicate_reference_for_donor_scoring():
    raw=np.random.default_rng(736).normal(size=(250,3,4))
    x,y=ext.endpoint_and_truth(raw,2)
    raw[:,2,:]*=10.
    u,v=ext.endpoint_and_truth(raw,2)
    np.testing.assert_equal(x,u)
    np.testing.assert_allclose(v,10.*y)
