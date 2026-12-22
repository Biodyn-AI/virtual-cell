"""Synthetic tests of fixed component mixtures and exact full-field reselection."""
import numpy as np
import pytest

from scripts import systems_redistribution_components as study


def fixture():
    rng=np.random.default_rng(42)
    bank={k:rng.normal(size=(6,3)) for k in study.INPUTS}
    bank['profile_average']=(2*bank['profile_median']+bank['regional_core']+bank['regional_mixed'])/4
    return bank


def test_all_weights_and_old_names():
    bank=fixture()
    p,c,m,r,v=(bank[k] for k in ('profile_median','regional_core','regional_mixed',
                               'regional','regional_convex'))
    expected=[bank['profile_average'],(p+c+m)/3,(p+m)/2,(p+c)/2,
              p/2+m/4+r/4,p/2+m/4+v/4,bank['profile_consensus']]
    values=study.mixtures(bank)
    assert list(values)==['profile_average','equal_thirds','half_mixed','half_core',
                          'swap_regional','swap_convex','profile_consensus']
    for actual,want in zip(values.values(),expected,strict=True):
        np.testing.assert_allclose(actual,want)
    assert study.PRESENT['half_core']=='50%:regional_core+profile_median'
    assert study.PRESENT['half_mixed']=='50%:regional_mixed+profile_median'
    bank['profile_average'][0,0]+=.001
    with pytest.raises(AssertionError):
        study.mixtures(bank)


@pytest.mark.parametrize('r',[2,3,4])
def test_exclude_reference_and_training_scales(r):
    raw=np.ones((8,2,2,r))
    raw[4,0,1,1]=0.
    raw[0,1,1,0]=7.
    folds=np.repeat(np.arange(4),2)
    y=study.targets(raw,folds,1.)
    assert y[0,0]==0.
    np.testing.assert_allclose(y[0,1:],2/(r-1))
    raw[1]*=1000
    np.testing.assert_array_equal(y[0],study.targets(raw,folds,1.)[0])


def test_reselection_retains_genuine_ties_and_only_removes_self():
    x=np.array([[5.,1.,1.,7.,6.,2.],[1.,4.,4.,5.,4.,3.],[2.,2.,2.,1.,2.,5.]])
    n=np.array([5,2,8])
    w=study.draws_for(len(n),51,689)
    losses=w@x/(w@n)[:,None]
    omitted={'a':1,'b':5,'c':0,'new':None}
    selected=study.best(x,n,w,omitted)
    for k,j in omitted.items():
        ids=[i for i in range(len(x.T)) if i!=j]
        cost,winners=selected[k]
        np.testing.assert_allclose(cost,losses[:,ids].min(1))
        np.testing.assert_array_equal(winners,np.array(ids)[losses[:,ids].argmin(1)])
    assert 2 in selected['a'][1] and 2 not in selected['new'][1]


def test_fringe_winner_not_pruned_by_full_sample():
    x=np.full((3,62),1000.)
    x[:,0]=[1,2,3]
    x[:,1]=[2,2,2]
    x[:,54]=[900,900,0]
    n=np.ones(3)
    w=study.draws_for(3,217,689)
    gain,winners=study.best(x,n,w,{'x':0,'y':1,'z':None})['x']
    assert 54 in winners
    np.testing.assert_allclose(gain,(w@x[:,1:]).min(1)/(w@n))


def test_omissions_and_repeat_required():
    q=dict(gain=.2,lower_97_5=.1,omissions=[.1,.2])
    assert study.passed([q,q])
    assert not study.passed([q,dict(q,lower_97_5=0)])
    assert not study.passed([q,dict(q,omissions=[.1,-.002])])
    assert study.schedule({'a':dict(q,gain=-.1),'b':q})==[16384,65536]
    assert study.schedule({'a':dict(q,gain=0)})==[16384]


def test_fixed_intervals_and_adaptive_field_against_naive_draws():
    rng=np.random.default_rng(42)
    n=np.array([3,5,4])
    labels=[*study.PRESENT.values(),'other','extra']
    bank=rng.random((len(n),len(labels)))
    candidates={k:rng.random(len(n)) for k in study.mixtures(fixture())}
    excluded={k:labels.index(study.PRESENT[k]) if k in study.PRESENT else None for k in candidates}
    for model,idx in excluded.items():
        if idx is not None:
            candidates[model]=bank[:,idx]
    report=study.compare(bank,n,labels,candidates,excluded,79)
    w=study.draws_for(len(n),79,689)
    denom=w@n
    losses=w@bank/denom[:,None]
    anchor=w@candidates[study.ANCHOR]/denom
    for model,idx in excluded.items():
        ids=[j for j in range(len(labels)) if j!=idx]
        row=report['field'][model]
        gap=losses[:,ids].min(1)-w@candidates[model]/denom
        assert row['rivals']==len(ids)
        assert row['gain']==pytest.approx(gap[0])
        np.testing.assert_allclose(row['omissions'],gap[1:4],atol=2e-15)
        assert row['omit_winner']==[labels[ids[j]] for j in losses[1:4,ids].argmin(1)]
        np.testing.assert_allclose([row['lower_97_5'],row['upper_97_5']],np.quantile(gap[4:],[.0125,.9875]))
        if model!=study.ANCHOR:
            direct=report['direct'][model]
            np.testing.assert_allclose(direct['omissions'],(w@candidates[model]/denom-anchor)[1:4],atol=2e-15)


def test_repeated_rotations_omit_self_before_selecting():
    labels=['a','b','c']
    old=np.array([[.25,.1,.2],[.1,.2,.3],[.08,.1,.1]])
    point={'profile_average':old[:,0],'other':old[:,1]}
    rows=study.rotation_checks(old,labels,point,{'profile_average':0,'other':1})
    assert rows['each'][1]['field']['profile_average']['winner']=='b'
    assert rows['each'][1]['field']['profile_average']['gain']==pytest.approx(.1)
    assert rows['drop'][2]['direct']['other']==pytest.approx(-.025)


def test_archived_candidates_match_all_chromosomes_and_rotations():
    bank=fixture()
    y=np.zeros((6,3))
    chrom=np.array(['Y','X','X','Z','Y','Z'])
    new=study.mixtures(bank)
    labels=list(bank)+[study.PRESENT['half_core'],study.PRESENT['half_mixed']]
    p=np.stack([*bank.values(),new['half_core'],new['half_mixed']])
    x=np.abs(p-y)
    sums=np.stack([x[:,chrom==c].mean(2).sum(1) for c in sorted(set(chrom))])
    splits=x.mean(1).T
    selected,rotations=study.reconstruct(y,chrom,bank,labels,sums,splits)
    for k in new:
        np.testing.assert_allclose(rotations[k],np.abs(new[k]-y).mean(0))
        assert selected[k].sum()/len(y)==pytest.approx(np.abs(new[k]-y).mean())
    sums[0,-1]+=.00001
    with pytest.raises(AssertionError):
        study.reconstruct(y,chrom,bank,labels,sums,splits)


def test_synthetic_packet_and_omissions(tmp_path,monkeypatch):
    from hashlib import sha256
    import json
    from vhcell.systems_field import build_field

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(study,'BASE',tmp_path)
    parent=tmp_path/'2026-12-18-systems-serum-frozen-data'
    home=tmp_path/'assessment'
    source=tmp_path/'predictions'
    for folder in (parent,home,source/'serum/Trento_primary'):
        folder.mkdir(parents=True)
    raw=np.ones((8,2,2,2))
    raw[:,1,1,1]=np.arange(1,9)
    axis=np.arange(8)
    np.savez(parent/'Trento.npz',common=axis,raw=raw)
    file=parent/'issued.json'
    file.write_text(json.dumps({'files':{'Trento.npz':digest(parent/'Trento.npz')}}))
    monkeypatch.setitem(study.ACQUISITIONS,'serum',digest(file))
    methods=['regional_core','regional_mixed','regional','regional_convex',
             'profile_median','profile_average','profile_consensus']
    labels,spec=build_field(methods)
    folds=axis%4
    chrom=np.array(list('12341234'))
    y=study.targets(raw,folds,.1)
    p=np.random.default_rng(42).normal(size=(7,8,2))
    p[5]=(p[0]+p[1]+2*p[4])/4
    packet='serum/Trento_primary/forecasts.npz'
    np.savez(source/packet,common=axis,chromosome=chrom,groups=folds,labels=methods,predictions=p)
    estimates=np.stack([w*p[i]+(1-w)*p[j] for i,j,w in spec])
    loss=np.abs(estimates-y)
    filename='serum_Trento_primary.npz'
    np.savez(home/filename,chromosomes=np.unique(chrom),counts=[2]*4,
             sums=np.stack([loss[:,folds==j].sum(1).mean(1) for j in range(4)]),
             points=loss.mean((1,2)),split_points=loss.mean(1).T,
             omissions=np.stack([loss[:,folds!=j].mean((1,2)) for j in range(4)]))
    issue=dict(methods=methods,files={packet:digest(source/packet)})
    record=dict(genes=8,q=.1,losses={filename:digest(home/filename)})
    settings=source,home,issue,dict(panels=dict(serum=dict(Trento_primary=record))),labels
    _,_,x,_,selected,_,_=study.load('serum','Trento_primary',settings,.1)
    np.testing.assert_array_equal(selected['half_core'],x[:,labels.index(study.PRESENT['half_core'])])
    issue['files'][packet]='1'*64
    with pytest.raises(ValueError):
        study.load('serum','Trento_primary',settings,.1)
