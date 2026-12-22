"""907. Literal path enumeration, clock boundaries, adjustment and comparative checks."""
import itertools
import numpy as np
import pytest
from scripts import systems_division_incidence as c
from scripts import systems_division_incidence_score as s
from scripts import systems_division_incidence_verify as v
from scripts import systems_division_calibration as calibration
from scripts import systems_division_events as e


def test_filter_equals_literal_hidden_path_distribution():
    start,matrix,intensity=c.grid()
    counts=np.array([[1.,0.,3.1,1.3],[0.,0.,0.,0.]])
    risk=np.array([[1.,1.5,2.,2.5],[0.,0.,0.,0.]])
    posterior=c.forecast(counts,risk)
    exact=np.zeros(9)
    likelihood=intensity[None,:]**counts[0,:,None]*np.exp(-intensity[None,:]*risk[0,:,None])
    for path in itertools.product(range(9),repeat=4):
        prob=start[path[0]]*likelihood[0,path[0]]
        for k in range(1,len(path)):
            prob*=matrix[path[k-1],path[k]]*likelihood[k,path[k]]
        exact+=prob*matrix[path[-1]]
    np.testing.assert_allclose(posterior[0],exact/exact.sum(),atol=2.e-14)
    np.testing.assert_allclose(posterior[1],start,atol=2.e-14)
    np.testing.assert_allclose(posterior,v.dynamic(counts,risk),atol=2.e-14)


def test_current_and_past_only_with_missing_image():
    t=np.repeat([6,12,24,30,36],2)
    f=np.tile([0,5],5)
    x=np.zeros((len(f),11))
    x[:,0]=t
    x[:,9]=np.log(10.)
    x[:,10]=f*.001+t*.0001
    clock,inv,cells,observed=c.windows(x,f)
    index=np.flatnonzero((clock[:,0]==0)&(clock[:,1]==24))[0]
    np.testing.assert_allclose(cells[index],[10,10,0,10])
    np.testing.assert_allclose(observed[index],60*np.array([6,12,0,24])*.0001)
    assert inv.shape==(6,)
    x[(t>24)|(f!=0),10]=.9
    changed=c.windows(x,f)
    np.testing.assert_equal(observed[index],changed[-1][index])
    with pytest.raises(ValueError):
        c.windows(np.r_[x,x[0:1]+np.eye(11)[10]],np.r_[f,f[0]])


def test_hazard_restores_stationary_probabilities_and_handles_endpoints():
    stationary,_,intensities=c.grid()
    values=np.array([0.,.0000001,.02,.1,.4,.9999,1.])
    conditionals=c.hazards(values)
    np.testing.assert_allclose(conditionals@stationary,values,atol=2.e-13,rtol=0.)
    assert (np.diff(conditionals,axis=1)>=0).all()
    assert (np.diff(conditionals,axis=0)>=0).all()
    np.testing.assert_allclose(conditionals,v.recover(values,intensities,stationary),atol=2.e-12)
    with pytest.raises(ValueError):
        c.hazards(np.array([1.01]))


def test_response_has_bounds_and_agrees_with_independent_active_sets():
    rng=np.random.default_rng(907)
    p=rng.random(200)
    y=(rng.random(120)>.7).astype(float)
    f=np.arange(len(y))%7
    delta=np.where(p>.5,-p,1.-p)
    for method in ('incidence','inc_level','inc_symmetric'):
        design,target=c.design(p,delta,method)
        beta=c.transfer(design[:120],target,f,y-p[:120])
        np.testing.assert_allclose(beta,v.enumerate_bounds(design[:120],target,f,y-p[:120]),atol=1.e-11)
        pred=p+design@beta
        assert pred.min()>=-1.e-14 and pred.max()<=1.+1.e-14
    beta=c.transfer(np.eye(4)*10,np.ones(4)/2,np.arange(4),np.array([12,10,-10,-20]))
    np.testing.assert_allclose(beta,[1,102/104,0,0])


def test_reassign_never_moves_across_images():
    base=np.array([.3,.5,.4,.2,.1,.7])
    order=np.array([.1,.7,.4,.2,.3,.5])
    adjusted=c.assign(base,order,np.array([1,1,1,2,1,1]),np.array([4,3,4,4,4,3]))
    np.testing.assert_allclose(adjusted,[.1,.7,.4,.2,.3,.5])


def test_field_and_replay():
    rng=np.random.default_rng(453)
    names=["old"+str(i) for i in range(208)]
    names[:8]=sorted(s.old.OTHER)
    names[167],names[177]="unrestricted_age","truncated_age"
    names[8]="phase_anchor"
    names[202:208]=s.b.NAMES[:-1]
    names+=["renewal",*c.geometry.NAMES,*e.NAMES,*calibration.NAMES,*c.NAMES[:-1]]
    labels,g=s.roster(names)
    assert len(labels)==28203 and len(g["history890"])==24532
    assert len(g["history395"])==20503 and len(g["local"])==23871
    assert labels.index("event_survival") in g["history890"]
    assert labels.index("renewal+event_survival") not in g["history890"]
    assert len(g["history896"])==26336 and labels.index("renewal+cal_time") not in g["history896"]
    f=np.repeat([1,2,3],4)
    h=np.tile([48,48,50,50],3)
    lag=np.tile([1,-1,0,3],3).astype(np.int8)
    birth=np.tile([0,0,1,1],3)
    p=rng.random((len(f),len(names)))
    ours=rng.random(len(f))
    loss,own,chance=s.old.losses(f,h,lag>0,p,[ours])
    labels,info=s.compare(names,loss,own,chance)
    info.update(n=len(lag),events=6,interruptions=3,units=3,components={})
    saved=dict(units=np.array([1,2,3]),labels=labels,loss=loss,candidate=own,chance=chance)
    title=info["comparisons"]["history896"]["winner"]
    selected=np.mean([p[:,names.index(k)] for k in title.split("+")],axis=0)
    info["breakdown"]=s.prior.diagnose(f,h,lag,birth,2,ours,selected)
    info["review"]=s.utility(f,h,lag,names,p,ours,selected)
    check=v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)
    assert check["rank"]==info["rank"]
    info["review"]["ours"]["found"]+=1
    with pytest.raises(AssertionError):
        v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)


def test_complete_forecast_excludes_later_images_and_reproduces_earlier_bank(monkeypatch):
    rng=np.random.default_rng(907)
    hour=np.repeat(np.arange(2,72,2),10)
    f=np.tile(np.repeat([5,6],5),35)
    x=np.zeros((len(f),11))
    x[:,0]=hour
    x[:,9]=np.log(10.)
    x[:,10]=(f+hour/2)/500.
    pilot=hour<48
    use=hour>=24
    lag=rng.choice([0,1,-1],size=pilot.sum(),p=[.65,.3,.05])
    y=lag[hour[pilot]>=24]>0
    key=np.arange((~pilot).sum())
    z=rng.uniform(0.,1.,size=(len(f),10))
    z[:,:2]=[.3,.1]
    anchor=np.zeros(len(f))
    for start,stop in [(24,36),(36,48),(48,72)]:
        earlier=lag[hour[pilot]<=start-2]
        events=(earlier>0).sum()
        pick=(hour>=start)&(hour<stop)
        anchor[pick]=(events*(z[pick,3]+z[pick,7])/2+16*events/len(earlier))/(events+16)
    rank=anchor[~pilot].reshape(-1,5)[:,::-1].ravel()
    monkeypatch.setattr(c,"context",lambda site:(x,f,key,y,z[use,:2],anchor[use],rank))
    def inputs(site):
        return x,f,lag,z,key
    monkeypatch.setattr(c.b,"inputs",inputs)
    historical=dict(names=np.array(["rank_legacy","phase_anchor"]),p=np.c_[rank,anchor[~pilot]])
    first,meta=c.fit("mock")
    assert v.refit_check("mock",meta,first,historical)<1.e-10
    x[hour>54,10]=.9
    anchor[hour>54]=.99
    second,other=c.fit("mock")
    held=first["hour"]<=54
    np.testing.assert_array_equal(first["pred"][held],second["pred"][held])
    assert meta["coefficients"]==other["coefficients"]
    assert abs(first["pred"][~held]-second["pred"][~held]).max()>.01
