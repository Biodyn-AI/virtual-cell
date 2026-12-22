import numpy as np
import pytest

from scripts.repeat_reliability import design, estimate, predict, summarize
from scripts.repeat_pooled_fit import SITES
from scripts.repeat_sparse_calibration import grams


def example():
    rng = np.random.default_rng(42)
    field = {mode+'_'+k: np.sort(rng.random((8,6,64)),axis=-1).astype('float32')
             for k in ('observed','distilled','continued','contextual','relative','anchored')
             for mode in ('stable','spectrum')}
    field['anchored'] = .5*(field['stable_anchored']+field['spectrum_anchored'])
    field['contextual'] = .5*(field['stable_contextual']+field['spectrum_contextual'])
    ref = rng.integers(0,8,(16,13))
    query = rng.integers(0,8,(8,7))
    return field,ref,query


def test_query_identity_and_permutation_equivariance():
    field,ref,query = example()
    base,terms = design(field,ref,query)
    np.testing.assert_allclose(base,.75*field['anchored']+.25*field['contextual'],atol=1.e-7)
    assert len(terms)>12 and all(t.shape==base.shape for t in terms.values())
    permuted = {k:v[::-1] for k,v in field.items()}
    new,other = design(permuted,ref[::-1],query[::-1])
    np.testing.assert_array_equal(new,base[::-1])
    assert list(other)==list(terms)
    for k in terms:
        np.testing.assert_allclose(other[k],terms[k][::-1],atol=1.e-7)


def test_no_hidden_or_extra_cells():
    field,ref,query = example()
    for r,q in [(ref[1:],query),(ref,np.c_[query,query]),(ref[:,:7],query),
                (np.zeros_like(ref)-1,query),(ref,query[:0])]:
        with pytest.raises(ValueError):
            design(field,r,q)


def test_observed_support_and_target_mismatch_are_distinct():
    field,ref,query = example()
    ref[:,:7] = 0
    query[:] = 0
    _,equal = design(field,ref,query)
    assert not equal['far_location'].any() and not equal['cd3_location'].any()
    query[:,0] = 5
    _,different = design(field,ref,query)
    assert different['far_location'].min()>0 and different['cd3_location'].min()>0
    ref[:,7:] = 9999
    _,other = design(field,ref,query)
    assert not np.array_equal(other['reference'],different['reference'])
    np.testing.assert_array_equal(other['far_location'],different['far_location'])


def test_leave_whole_site_out_and_valid_projection():
    field,ref,query = example()
    base,terms = design(field,ref,query)
    moment = grams(base,terms,np.zeros((8,6)))
    groups = {site:[moment] for site in SITES}
    before = estimate(list(terms),groups)
    groups[SITES[0]] = [grams(base,terms,np.full((8,6),100))]
    after = estimate(list(terms),groups)
    assert before['omitted'][SITES[0]]==after['omitted'][SITES[0]]
    assert before['deploy']!=after['deploy']
    out = predict(base,terms,before['deploy'])
    assert list(out)==['starting_short','stack','shape','reliability']
    for p in out.values():
        assert p.min()>=0 and p.max()<=1 and np.diff(p).min()>=0
    with pytest.raises(ValueError):
        estimate(list(terms),{SITES[0]:[moment]})


def test_pair_and_nominee_index():
    names = ['limited','anchored','starting_short','stack','shape','reliability']
    scores = np.tile([7.,5.,4.,3.,2.,1.],(8,1))
    # Squared losses of constant scalar forecasts. Distinct from the actual candidate.
    raw = np.c_[scores[:,:-1]**2,np.stack([((scores[:,a]+scores[:,b])/2)**2
                        for a,b in zip(*np.triu_indices(5,1))],axis=1),scores[:,-1]**2]
    summary = summarize(names,raw,draws=250)
    assert summary['methods'][-1]=='reliability'
    assert summary['primary']['competitors']==35
    assert summary['primary']['loss']==1 and summary['primary']['rank']==1
    assert summary['primary']['winner']=='shape'
    assert len(summary['direct'])==5
    assert all(v['loss']==1. for v in summary['direct'].values())
