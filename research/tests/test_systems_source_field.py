"""Direct finite resampling comparisons for 722, including every mixture."""
import numpy as np
import pytest

from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders, draws_for, screen


def test_draws_are_shared_chromosome_bootstraps():
    w = draws_for(7,50,637)
    gen = np.random.default_rng(637)
    expected = [np.bincount(gen.integers(7,size=7),minlength=7) for _ in range(50)]
    np.testing.assert_equal(w[0],np.ones(7))
    np.testing.assert_equal(w[1:8],1-np.eye(7))
    np.testing.assert_equal(w[8:],expected)


@pytest.mark.parametrize('pooled',[True,False])
def test_two_nominees_dense_oracle_with_ties(pooled):
    labels = ['zero','ref','one','two','tree']
    names,spec = build_field(labels)
    groups = contenders(labels,spec,2,{'zero','tree'},('one','two'))
    assert len(groups['one']['field'])==22
    assert len(groups['one']['own_pairs'])==12
    assert len(groups['one']['historical'])==5
    assert len(groups['one']['controls'])==5
    assert set(groups['one']['field'])==set(groups['one']['new'])|set(groups['one']['historical'])
    rng = np.random.default_rng(722)
    sizes = rng.integers(4,25,size=(2 if pooled else 1,6))
    if pooled:
        sizes[1,2] = 0
    values = sizes[:,:,None]*rng.uniform(.5,1.5,size=(*sizes.shape,len(names)))
    values[...,5:7] = .20*sizes[:,:,None]
    values[...,9] = .07*sizes
    values[0,1,9] = 1.25*sizes[0,1]
    draws = 300
    stats = compare(values,sizes,names,len(labels),groups,draws,637)
    w = draws_for(6,draws,637)
    scores = np.mean([(w@v)/(w@n)[:,None] for v,n in zip(values,sizes,strict=True)],axis=0)
    for model,contests in groups.items():
        by_key = {r['comparison']:r for r in stats[model]}
        for key,ids in contests.items():
            row = by_key[key]
            best = scores[:,ids].min(1)
            difference = best-scores[:,labels.index(model)]
            assert row['winner']==names[ids[np.argmin(scores[0,ids])]]
            assert row['rivals']==len(ids)
            assert row['gain']==pytest.approx(difference[0])
            np.testing.assert_allclose(row['omissions'],difference[1:7],atol=1.e-14)
            for tag,alpha in [('95',.025),('97_5',.0125),('98_75',.00625)]:
                assert row['lower_'+tag]==pytest.approx(np.quantile(difference[-draws:],alpha))
                assert row['upper_pct_'+tag]==pytest.approx(
                    np.quantile((100*difference/best)[-draws:],1-alpha))
            assert row['winner'] in by_key
        for key in set(labels)-{model}:
            assert by_key[key]['rivals']==1


def test_pooled_lower_bound_proof_with_absent_chromosome():
    counts = np.array([[100,4,0],[25,300,5]])
    means = np.array([[[1.,2.,.65],[1.,2.,2.],[0.,0.,0.]],
                      [[1.,.5,1.25],[1.,.75,1.5],[1.,.75,1.25]]])
    values = counts[:,:,None]*means
    # Second option loses by at least 1 in the first component and gains at most .5 elsewhere.
    keep = screen(values,counts,np.arange(3),0)
    np.testing.assert_array_equal(keep,[0,2])


def test_zero_rival_error_does_not_invent_percentage():
    labels = ['zero','ref','one','tree']
    names,spec = build_field(labels)
    sizes = np.ones((1,4))
    values = np.ones((1,4,len(spec)))
    values[:,:,0] = 0.
    groups = contenders(labels,spec,2,{'zero','tree'},('one',))
    record = compare(values,sizes,names,4,groups,50,637)['one']
    row = next(r for r in record if r['comparison']=='field')
    assert row['undefined']==50 and row['lower_pct_98_75'] is None
    assert row['gain_pct'] is None and row['gain']==-1.
