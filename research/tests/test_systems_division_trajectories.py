"""Restrictions on inputs and recording-level scoring for study 884."""
import numpy as np
import pytest
from scripts import systems_division_trajectories as a
from scripts import systems_division_trajectories_score as s


def observation(t, key, column=1.):
    return (t,key,t,1.,4.,2.,.05*t,.1,column,0.)


@pytest.mark.parametrize("rate",[2,4])
def test_truncation_orientation_and_gaps(rate):
    last=2*rate
    obs=[observation(t,100+t) for t in range(last+1)]
    edges=[(101+t,100+t) for t in range(last)]
    def walk():
        return a.history(obs,edges,rate,[100+last],[2])
    current=walk()
    np.testing.assert_array_equal(current[0,:,0],np.arange(last,-1,-rate//2))
    obs.extend([observation(last+1,901,555),observation(last+1,902)])
    edges.extend([(901,last+100),(last+100,902)])
    np.testing.assert_array_equal(current,walk())
    obs.append(observation(last,903))
    edges.append((903,last+99))
    with pytest.raises(ValueError):
        walk()
    edges.pop()
    edges.pop(0)
    with pytest.raises(ValueError):
        walk()


def test_geometry_and_no_later_image_pooling():
    row=dict(POSITION_X=2,POSITION_Y=4,ELLIPSE_X0=1,ELLIPSE_Y0=-1,ELLIPSE_THETA=0,
             AREA=4,ELLIPSE_ASPECTRATIO=3,SOLIDITY=1,CIRCULARITY=.7,ID=17,FRAME=3,
             MEAN_INTENSITY_CH1=3)
    v=a.ellipse(row)
    row.update(MEAN_INTENSITY_CH1=556,ELLIPSE_THETA=np.pi)
    np.testing.assert_allclose(v,a.ellipse(row),atol=1.e-14)
    np.testing.assert_allclose(v[6:10],[.5,-.5,np.log(3),0])
    axis=a.box(dict(centroid=(.1,.2),bbox=(.125,.3,.04,.08),area=16))
    np.testing.assert_allclose(axis[4:],[6.4,25.6,-np.log(2),0])
    seq=np.array([[observation(j,11,3*i)[2:] for j in range(4,-1,-1)] for i in range(3)])
    clock=np.array([2,2,4])
    left=a.features(seq,clock)
    seq[2]+=100
    right=a.features(seq,clock)
    np.testing.assert_array_equal(left[0][:2],right[0][:2])
    np.testing.assert_array_equal(left[1][:2],right[1][:2])
    seq[0,1,4]+=2
    new=a.features(seq,clock)
    np.testing.assert_array_equal(right[0],new[0])
    assert np.any(right[1]!=new[1])


def test_query_exchange_and_two_hazards():
    f=np.array([1,1,2,2,1])
    h=np.array([48,50,48,48,48])
    np.testing.assert_array_equal(a.exchange(f,h),[4,1,3,2,0])
    assert a.combine(.2,.3)==pytest.approx(.44)
    rng=np.random.default_rng(42)
    n=121
    x=rng.normal(size=(n+5,30))
    fixed=rng.normal(size=(n+5,2))
    pulse=rng.normal(size=(n+5,3))
    lag=rng.integers(-1,5,size=n)
    refs=rng.uniform(size=(5,4))
    p=a.fit(x,f,h,lag,2,fixed,pulse,refs)
    assert p.shape==(5,7) and np.all((0<=p)&(p<=1))
    np.testing.assert_allclose(p[:,0],refs.mean(1))
    np.testing.assert_allclose(p[:,-1],(p[:,0]+p[:,1])/2)
    np.testing.assert_array_equal(p[1,-1],p[1,-2])


def test_roster_and_direct_pair_losses():
    names=["old"+str(i) for i in range(208)]
    names[:8]=sorted(s.old.OTHER)
    names+=["renewal",*a.NAMES[:-1]]
    labels,g=s.roster(names)
    assert len(labels)==23220 and len(g["history876"])==21737
    assert len(g["history395"])==20503 and len(g["local"])==19306
    assert labels.index("renewal") in g["history876"]
    assert labels.index("old200+renewal") not in g["history876"]
    rng=np.random.default_rng(457)
    p=rng.random((8,len(names)))
    y=np.array([1,0]*4,dtype=bool)
    units=np.repeat([1,2],4)
    costs,ref,trial=s.old.losses(units,np.full(len(y),48),y,p,[p.mean(1)])
    _,info=s.compare(names,costs,ref,trial)
    direct=(((p[:,2]+p[:,9])/2-y)**2).reshape(2,4).mean(1)
    np.testing.assert_allclose(costs[:,labels.index(names[2]+"+"+names[9])],direct)
    full=info["comparisons"]["full"]
    assert full["brier"]==pytest.approx(costs.mean(0).min())
    assert full["omission"]==pytest.approx(sorted(costs.min(1)-ref))


def test_full_replay_paired_omission_selection():
    from scripts import systems_division_trajectories_verify as v
    rng=np.random.default_rng(814)
    names=["old"+str(i) for i in range(208)]
    names[:8]=sorted(s.old.OTHER)
    names[202:208]=s.b.NAMES[:-1]
    names[167],names[177]="unrestricted_age","truncated_age"
    names+=["renewal",*a.NAMES[:-1]]
    f=np.repeat([1,2,3],4)
    h=np.tile([48,48,50,50],3)
    y=rng.integers(0,2,size=len(f),dtype=np.int8)
    p=rng.random((len(f),len(names)))
    ours=rng.random(len(f))
    loss,own,chance=s.old.losses(f,h,y>0,p,[ours])
    labels,info=s.compare(names,loss,own,chance)
    info.update(n=len(y),events=int(y.sum()),interruptions=0,units=3,components={})
    saved=dict(units=np.array([1,2,3]),labels=labels,loss=loss,candidate=own,chance=chance)
    check=v.replay("all",f,h,y,names,p,ours,saved,info)
    assert check["rank"]==info["rank"]
    info["comparisons"]["local"]["omission"][0]+=.001
    with pytest.raises(AssertionError):
        v.replay("all",f,h,y,names,p,ours,saved,info)
