"""Non-biological fixtures for history alignment, graph features and scoring."""
import itertools
import numpy as np
import pytest
from scripts import systems_division_neighborhood as m
from scripts import systems_division_neighborhood_score as scorer
from scripts import systems_division_neighborhood_verify as audit


def example():
    rng=np.random.default_rng(966)
    h=np.repeat(np.arange(24,72,2),18)
    field=np.tile(np.repeat(np.arange(3),6),24)
    x=np.zeros((len(h),30))
    x[:,0]=h
    x[:,1]=rng.integers(2,25,len(x))
    x[:,2]=rng.integers(0,2,len(x))
    x[:,15]=np.log(16.)
    xy=rng.normal(size=(len(x),2))*5
    delta=rng.normal(size=(len(x),5,2))
    delta[:,0]=0
    raw=rng.uniform(.001,.7,(len(x),2))
    return x,field,xy,delta,raw


def test_scene_matches_independent_math_and_invariances():
    x,f,xy,delta,raw=example()
    expected=audit.spatial(x,f,xy,delta,raw)
    observed=m.spatial(x,f,xy,delta,raw)
    transform=np.array([[0,1],[-1,0]])
    shifted=x.copy()
    shifted[:,15]+=np.log(121.)
    moved=m.spatial(shifted,f,11*xy@transform+1100,delta@transform,raw)
    for k in m.MODES:
        np.testing.assert_allclose(observed[k],expected[k],atol=2.e-12)
        np.testing.assert_allclose(moved[k],expected[k],atol=2.e-12)


def test_self_exclusion_same_frame_only_and_identical_ages():
    x,f,xy,delta,raw=example()
    before=m.spatial(x,f,xy,delta,raw)
    raw[0]=[.99,.99]
    x[0,1:3]=[2,1]
    raw[6:]=.88
    xy[6:]=1.
    after=m.spatial(x,f,xy,delta,raw)
    for k in set(m.MODES)-{'self'}:
        np.testing.assert_allclose(after[k][0],before[k][0],atol=2.e-14)
    assert np.max(abs(before['field'][1:6]-after['field'][1:6]))>1.e-3


def test_isolated_and_instantaneous_are_distinct():
    x,f,xy,delta,raw=example()
    one=m.spatial(x[:1],f[:1],xy[:1],delta[:1],raw[:1])
    np.testing.assert_array_equal(one['field'],0.)
    a=m.spatial(x,f,xy,delta,raw)
    b=m.spatial(x,f,xy,0*delta,raw)
    np.testing.assert_allclose(b['instant'],b['field'],atol=2.e-14)
    np.testing.assert_allclose(b['instant'][:,4:6],a['instant'][:,4:6],atol=2.e-14)
    assert np.max(abs(a['instant'][:,4:6]-a['field'][:,4:6]))>.1


def test_coordinates_no_tracks_or_future_used(tmp_path):
    p=tmp_path/'image.xml'
    p.write_text('<root><Spot FRAME="96" ID="5" AREA="2" ELLIPSE_ASPECTRATIO="1" POSITION_X="2" POSITION_Y="4"/>'
                 '<Spot FRAME="200" ID="77"/><Edge SPOT_SOURCE_ID="5"/></root>')
    records=list(m.clemson(p,1,{5}))
    assert records==[(1,24.,5,2.,4.,2.,1.)]
    x=np.zeros((1,30))
    x[0,[0,15]]=24,np.log(2)
    np.testing.assert_equal(m.match(x,[1],[5],records),[[2,4]])
    with pytest.raises(ValueError):
        m.match(x,[1],[5],records+records)
    with pytest.raises(ValueError):
        m.match(x,[1],[7],records)


def test_head_calibration_and_workload_placement():
    x,f,xy,delta,raw=example()
    rng=np.random.default_rng(966)
    lag=rng.integers(-1,4,int(sum(x[:,0]<48)))
    base=rng.uniform(.01,.7,len(lag))
    maps=m.spatial(x,f,xy,delta,raw)
    p,stats=m.forecast(maps,raw,lag,f,x[:,0],base)
    check=audit.model(audit.spatial(x,f,xy,delta,raw),raw,lag,f,x[:,0],base,p,stats)
    assert check['forecasts']<1.e-10 and check['gradient']<2.e-6
    stats['field'][0]['coef'][0]+=.01
    with pytest.raises(AssertionError):
        audit.model(maps,raw,lag,f,x[:,0],base,p,stats)
    maps['field'][-1]+=7
    changed,_=m.forecast(maps,raw,lag,f,x[:,0],base)
    np.testing.assert_array_equal(p[:-6],changed[:-6])


# Extend the study 954 roster and exact three-cluster calculation.
def test_common_budget_is_per_image_with_fractional_ties():
    score = np.array([[.9,.05,.12],[.9,.1,.08],[.9,.12,.08],
                      [.7,.05,.12],[.1,.01,.15],[.8,.03,.09]])
    hits = np.array([1,0,1,0,0,1],bool)
    idx = np.array([0,0,0,1,1,1])
    hours = np.full(6,48)
    record = scorer.matched(idx,hours,hits,score)
    np.testing.assert_allclose(record['pilot']['found'],[4/3,1,1.5])
    np.testing.assert_allclose(record['prior']['found'],[5/3,2,1])
    audit.matched(idx,hours,hits,score,record)


def test_full_contest_keeps_prior_groups_and_all_omissions():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(scorer.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    earlier = m.parent.parent.parent
    names += list(earlier.parent.parent.parent.NAMES)+list(earlier.parent.parent.NAMES)
    names += list(earlier.parent.NAMES)+list(earlier.NAMES)+list(m.parent.parent.NAMES)+list(m.parent.NAMES)+list(m.NAMES[:-1])
    labels,groups = scorer.roster(names)
    assert len(labels)==48516 and len(groups['history954'])==44851
    assert len(groups['local'])==25651
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(954)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random(3),rng.random(3)
    _, result, dropped = scorer.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),result['comparisons']['full']['absolute']['95'])
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[keep].mean(0).min()-own[keep].mean())


def test_scalar_neighbor_effect_excludes_focal_and_counts_motion():
    x,f,xy,delta,raw=example()
    grid=m.spatial(x,f,xy,delta,raw)['field']
    for i in range(6):
        w=[]
        marks=[]
        for j in range(6):
            if i==j:
                continue
            squared=sum(np.sum(((xy[i]-xy[j])/4.-delta[i,t]+delta[j,t])**2) for t in range(5))
            w.append(np.exp(-squared/40))
            marks.append(float(x[j,2]==1 and x[j,1]<=6))
        expected=sum(v*(a-np.mean(marks)) for v,a in zip(w,marks,strict=True))/(3+sum(w))
        np.testing.assert_allclose(grid[i,[0,4,6]],[np.mean(marks),np.log(1+sum(w)),expected],atol=2.e-15)


def test_granada_byte_projection_blocks_unwanted_and_future(tmp_path):
    import json
    cell={'video_id':5,'category_id':1,'id':8,'bbox':[0,0,.4,.2],'area':17.,
          'first_frame':0,'hidden':'sentinel','centroid':[.2,.7],'iscrowd':0,'time_step':76}
    file=tmp_path/'source.json'
    for changed in ['later','unavailable']:
        file.write_text(json.dumps({'images':[{'frame_id':28,'video_id':5}],
                                    'annotations':[{**cell,'hidden':changed},
                                                   {**cell,'id':9,'time_step':82,'area':987.}]}))
        assert list(m.granada(file,{(5,8)}))==[(5,24.,8,204.8,716.8,17.,2.)]
