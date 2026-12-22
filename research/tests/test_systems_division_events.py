"""890. Controlled tests of the pilot-only survival targets and paired audit."""
import numpy as np
import pytest
import torch
from scripts import systems_division_events as e
from scripts import systems_division_events_score as s
from scripts import systems_division_events_verify as v


@pytest.mark.parametrize("rate",[2,4])
def test_successor_horizon_and_branching(rate):
    obs=[(j,j+100) for j in range(40*rate,48*rate+1)]
    edges=[(i[1]+1,i[1]) for i in obs[:-1]]
    hour=np.arange(40,47,2)
    keys=hour*rate+100
    lag=np.zeros(4,dtype=int)
    def walk():
        return e.successor(obs,edges,rate,keys,hour,lag)
    expected=[1,2,3,-1]
    np.testing.assert_array_equal(walk(),expected)
    obs.append((47*rate,11224))
    edges.append((11224,47*rate+99))
    np.testing.assert_array_equal(walk(),expected)
    obs.append((43*rate,11225))
    edges.append((11225,43*rate+99))
    with pytest.raises(ValueError):
        walk()
    lag[1]=1
    np.testing.assert_array_equal(walk(),[1,-1,3,-1])
    with pytest.raises(ValueError):
        e.successor(obs,edges,rate,keys,hour+2,lag)


def test_late_labels_require_survival_and_observed_time():
    lag=np.array([0,0,3,-1,0,0],np.int8)
    links=np.array([1,2,-1,-1,5,-1])
    expected=[[0,0,4,-1],[0,4,-1,-1],[4,-1,-1,-1],[1,-1,-1,-1],
              [0,0,-1,-1],[0,-1,-1,-1]]
    np.testing.assert_array_equal(e.targets(lag,2,links),expected)
    links[2]=3
    with pytest.raises(ValueError):
        e.targets(lag,2,links)


def test_projection_and_masked_likelihood():
    x=np.zeros((4,30),np.float32)
    x[:,1]=[5,6,9,13]
    x[:,2:8]=[1,1,18,0,1,2]
    lead=e.projection(x)
    assert lead.shape[:2]==(4,4)
    assert np.all(np.diff(lead[:,:,1],axis=1)>0)
    assert np.all(np.diff(lead[:,:,2],axis=1)>=0)
    assert np.all(np.diff(lead[:,:,3],axis=1)<0)
    states=torch.tensor([[0,1,-1],[2,-1,-1]],dtype=torch.long)
    logits=torch.zeros((2,3,6))
    original=e.masked(logits,states)
    logits[states==-1]=100.
    assert e.masked(logits,states)==original
    assert float(original)==pytest.approx(np.log(6.))


def test_feature_separation_shapes_and_image_isolation():
    rng=np.random.default_rng(312)
    x=rng.random((8,30),dtype=np.float32)
    x[:,0]=np.repeat([2,4,6,48],2)
    x[:,1]=np.arange(8)+2
    f=np.ones(len(x))
    history=rng.normal(size=(8,56)).astype(np.float32)
    a=e.features(x,f,history,6)
    x[-1,11]=1000.
    b=e.features(x,f,history,6)
    np.testing.assert_array_equal(a[:6],b[:6])
    x[:,1:8]=0
    d=e.features(x,f,history,6)
    np.testing.assert_array_equal(d,e.features(x,f,history,6,mask_lineage=True))
    lead=e.projection(x)
    y=np.array([[0,0,1,-1],[0,4,-1,-1],[5,-1,-1,-1],[2,-1,-1,-1],
                [0,0,-1,-1],[0,3,-1,-1]])
    p=e.train(a,lead,y,0,steps=4)
    assert p.shape==(2,6) and np.all(p>=0)
    np.testing.assert_allclose(p.sum(1),1.,atol=2.e-6)
    q=e.pool(np.array([.3,.01]),np.array([.8,.4]))
    assert np.all(q>[.3,.01]) and np.all(q<[.8,.4])


def test_paired_field_timing_and_replay():
    rng=np.random.default_rng(453)
    names=["old"+str(i) for i in range(208)]
    names[:8]=sorted(s.old.OTHER)
    names[167],names[177]="unrestricted_age","truncated_age"
    names[202:208]=s.b.NAMES[:-1]
    names+=["renewal",*s.prev.NAMES,*e.NAMES[:-1]]
    labels,g=s.roster(names)
    assert len(labels)==24531 and len(g["history884"])==23221
    assert len(g["history395"])==20503 and len(g["local"])==20503
    assert labels.index("pose_pulse") in g["history884"]
    assert labels.index("renewal+pose_pulse") not in g["history884"]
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
    title=info["comparisons"]["history884"]["winner"]
    selected=np.mean([p[:,names.index(k)] for k in title.split("+")],axis=0)
    info["breakdown"]=s.diagnose(f,h,lag,birth,2,ours,selected)
    check=v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)
    assert check["rank"]==info["rank"]
    info["comparisons"]["history884"]["omission"][0]+=.001
    with pytest.raises(AssertionError):
        v.replay("all",f,h,lag,names,p,ours,saved,info,birth,2)
