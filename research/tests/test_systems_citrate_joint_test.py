import numpy as np
import pytest
from scripts import systems_citrate_joint_parent as parent


def test_rebuild_uses_every_old_ingredient_and_checks_donor_averaging():
    names = ['a','b','pair','c']
    d = np.array([4,4,9])
    err = np.arange(3*3*6,dtype=float).reshape(3,3,6)/100.
    scores = .5*abs(err).sum(2)
    a = np.stack([scores[d==i].mean(0) for i in [4,9]])
    loss = np.column_stack((a[:,:2],np.ones(2),a[:,2]))
    v = parent.singles(names,loss,[0,1],['c','a','b'],err[:,[2,0,1]],d)
    np.testing.assert_equal(v,err)
    with pytest.raises(ValueError):
        parent.singles(names,loss,[0,1],['c','a','b'],err,d)
    with pytest.raises(ValueError):
        parent.singles(names,loss,[0,1],['c','b'],err[:,:2],d)


def test_all_donor_multiplicities_and_reselection_match_direct():
    from scripts import systems_citrate_joint_resampling as sampling
    rng = np.random.default_rng(42)
    a = rng.uniform(.002,.1,(8,71))
    weights,freq = sampling.schedule(8)
    assert weights.shape==(1+8+65536+6435,8) and freq.sum()==8**8
    for start in range(0,len(weights),1024):
        w = weights[start:start+1024]
        expected = (w@a).min(1)
        np.testing.assert_allclose(sampling.best(a,w),expected,rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(sampling.best(a,w,replay=True),expected,rtol=0.,atol=1.e-14)
    for i in range(8):
        np.testing.assert_allclose(weights[i+1]@a,np.delete(a,i,axis=0).mean(0))
    assert np.unique((weights@a).argmin(1)).size>3
    with pytest.raises(ValueError):
        sampling.best(a[:-1],weights)


def test_quartile_pairs_and_donor_averages_use_all_historical_individuals():
    from scripts import systems_citrate_joint_test as score
    rng = np.random.default_rng(42)
    err = rng.normal(size=(6,12,6))
    d = np.repeat([0,1,2],(3,2,1))
    names = ['a','b','c']+score.issue.NAMES
    terms,loss,controls,stop = score.expansion(err,names,d)
    assert len(terms)==9+3*(3*9+36)
    assert len(controls)==8+3*28
    assert stop==8+3*(3*8+28)
    assert terms[-1]==score.NOMINEE and all(score.NOMINEE+' ' not in k for k in terms[:stop])
    for key,a,b,w in [('mix75(a | joint878)',0,-1,.75),('mix25(b | joint878/no_pair)',1,4,.25)]:
        expected = [np.mean([abs(w*v[a]+(1-w)*v[b]).sum()/2 for v in err[d==i]]) for i in [0,1,2]]
        np.testing.assert_allclose(loss[:,terms.index(key)],expected)


def test_weighted_limits_and_undefined_relative_contrasts():
    from scripts import systems_citrate_joint_test as score
    v = np.array([-.02,.001,.025])
    w = np.array([99,1,100])
    lo = score.intervals(v,w)
    assert lo['lower975']==-.02 and lo['upper975']==.025
    is_zero = score.intervals(v,None,np.array([1.,0.,1.]))
    assert is_zero['lower95'] is None and is_zero['upper99375'] is None
    np.testing.assert_allclose(score.intervals(v,None)['lower975'],np.quantile(v,.0125))


def test_qualification_requires_both_laboratories_and_no_adverse_upper_bound():
    from scripts import systems_citrate_joint_test as score
    rows = [dict(site=s,endpoint='TV',margin=0,comparison='field',method='sample',draws=n,
                 gain=.11,lower975=.01,upper975=.2,min_omit=.001)
            for s in parent.SITES for n in (16384,65536)]
    assert score.decision(rows,['field'])['passes']
    rows[0]['min_omit'] = -.01
    assert not score.decision(rows,['field'])['passes']
    rows[0]['min_omit'] = .01
    rows[-1]['lower975'] = -.2
    assert score.decision(rows,['field'])['passes']
    rows[-1]['upper975'] = -.01
    assert not score.decision(rows,['field'])['passes']
    with pytest.raises(ValueError):
        score.decision(rows[1:],['field'])
