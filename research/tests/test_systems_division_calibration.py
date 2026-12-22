"""896. Future exclusion, composition calibration, threshold utility and paired replay."""
import numpy as np
import pytest
from scripts import systems_division_calibration as c
from scripts import systems_division_calibration_score as s
from scripts import systems_division_calibration_verify as v
from scripts import systems_division_events as e


def test_censoring_later_labels_and_cutoff():
    hour=np.arange(2,72,2)
    y=np.zeros((23,4),int)
    before,after,status=c.blocks(hour,y,24)
    np.testing.assert_array_equal(hour[before],np.arange(2,24,2))
    np.testing.assert_array_equal(hour[after],np.arange(24,36,2))
    np.testing.assert_array_equal(status[-1],[0,-1,-1,-1])
    np.testing.assert_array_equal(status[-2],[0,0,-1,-1])
    y[hour[:23,None]+2*np.arange(1,5)[None,:]>24]=5
    np.testing.assert_array_equal(c.blocks(hour,y,24)[2],status)
    with pytest.raises(ValueError):
        c.blocks(hour,y,26)


def evidence(n=150):
    rng=np.random.default_rng(59)
    h=rng.dirichlet(np.ones(6),n)
    z=rng.uniform(.001,.88,(n,10))
    weight=np.full(n,.8)
    rate=np.full(n,.025)
    return h,z,weight,rate


def test_features_and_controls():
    h,z,w,b=evidence()
    a,prior=c.design(h,z,w,b,"cal_time")
    anchor=w*(z[:,3]+z[:,7])/2+(1-w)*b
    np.testing.assert_allclose(np.exp(prior).sum(1),1)
    np.testing.assert_allclose(np.exp(prior[:,2:]).sum(1),anchor)
    assert a.shape[0]==len(z)
    altered=h[:,[0,1,5,4,3,2]]
    for left,right in zip(c.design(h,z,w,b,"cal_no_timing"),c.design(altered,z,w,b,"cal_no_timing")):
        np.testing.assert_allclose(left,right,atol=1.e-12)
    z2=z.copy()
    z2[:,[2,3,4,8]]=.999
    for left,right in zip(c.design(h,z,w,b,"cal_no_tree"),c.design(h,z2,w,b,"cal_no_tree")):
        np.testing.assert_allclose(left,right,atol=1.e-12)
    for left,right in zip(c.design(h,z,w,b,"cal_no_hazard"),c.design(h[::-1],z,w,b,"cal_no_hazard")):
        np.testing.assert_array_equal(left,right)


def test_pilot_only_fit_and_stationarity():
    h,z,w,b=evidence()
    f=np.tile([1,2],75)
    y=np.tile(np.arange(6),20)
    a,prior=c.design(h,z,w,b,"cal_time")
    pred,record=c.calibrate(a,prior,f,y)
    assert pred.shape==(30,) and np.all((pred>0)&(pred<1)) and record["gradient"]<.005
    a[-1]*=300
    second,other=c.calibrate(a,prior,f,y)
    np.testing.assert_array_equal(pred[:-1],second[:-1])
    np.testing.assert_array_equal(record["coef"],other["coef"])


def test_alerts_and_fixed_utility():
    y=np.array([1,1,0,0,1,0],bool)
    p=np.array([.1,.09,.2,.3,.2,.08])
    f=np.array([1,1,1,2,2,2])
    alert,rate=s.alerts(y,p,f)
    assert alert["found"]==2 and alert["false"]==2 and alert["missed"]==1 and alert["alerts"]==4
    np.testing.assert_allclose(rate,1000*np.repeat((1-1/9)/3,2))


def test_field_and_replay():
    rng=np.random.default_rng(453)
    names=["old"+str(i) for i in range(208)]
    names[:8]=sorted(s.old.OTHER)
    names[167],names[177]="unrestricted_age","truncated_age"
    names[8]="phase_anchor"
    names[202:208]=s.b.NAMES[:-1]
    names+=["renewal",*s.prev.NAMES,*e.NAMES,*c.NAMES[:-1]]
    labels,g=s.roster(names)
    assert len(labels)==26335 and len(g["history890"])==24532
    assert len(g["history395"])==20503 and len(g["local"])==22155
    assert labels.index("event_survival") in g["history890"]
    assert labels.index("renewal+event_survival") not in g["history890"]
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
    title=info["comparisons"]["history890"]["winner"]
    selected=np.mean([p[:,names.index(k)] for k in title.split("+")],axis=0)
    info["breakdown"]=s.prior.diagnose(f,h,lag,birth,2,ours,selected)
    info["review"]=s.utility(f,h,lag,names,p,ours,selected)
    check=v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)
    assert check["rank"]==info["rank"]
    info["review"]["ours"]["found"]+=1
    with pytest.raises(AssertionError):
        v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)


def test_forward_model_never_sees_labels_beyond_boundary(monkeypatch):
    x=np.zeros((35,30),np.float32)
    x[:,0]=np.arange(2,72,2)
    x[:,1]=x[:,0]
    f=np.ones(len(x))
    track=np.zeros((len(x),56),np.float32)
    y=np.zeros((23,4),int)
    def learner(features,lead,status,seed,steps):
        p=.2+np.sum(status>=2)*.001
        return np.tile([p,1-p,0.,0.,0.,0.],(len(features)-len(status),1))
    monkeypatch.setattr(e,"train",learner)
    h=c.forward(x,f,y,track)[0]
    y[x[:23,0,None]+2*np.arange(1,5)[None,:]>36]=4
    track[x[:,0]>=48]+=100.
    k=c.forward(x,f,y,track)[0]
    np.testing.assert_array_equal(h[x[:,0]<48],k[x[:,0]<48])
    assert np.any(h[x[:,0]>=48]!=k[x[:,0]>=48])
