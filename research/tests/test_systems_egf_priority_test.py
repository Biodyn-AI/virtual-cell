import numpy as np
import pytest

from scripts import systems_egf_priority_test as score


def test_full_field_and_quantile_blends():
    names,spec,g = score.field()
    assert len(set(names))==len(names)==64+4788+6048+1
    assert len(g['historical'])==4845 and len(g['single'])==63
    assert len(g['own_pairs'])==189 and len(g['controls'])==4+18
    assert len(g['field'])==len(names)-191
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert set(g['controls'])<=set(g['field'])
    assert all(57 not in spec[i][:2] for i in g['field'])
    assert [names[i] for i in g['historical']]==score.magnitude.fields()[0]


def test_percentile_confidence_preserves_ties_zero_and_order():
    p = np.array([[-.1,.1,-.4,.0,.13],[0.,0.,0.,0.,0.]])
    z = score.confidence(p)
    np.testing.assert_allclose(z[0],[-.4,.4,-.9,0.,.7])
    np.testing.assert_equal(z[1],0.)
    np.testing.assert_equal(z,score.confidence(p*2))


def test_shortlists_match_naive_mixing_with_nonuniform_scales():
    rng = np.random.default_rng(42)
    p = rng.normal(size=(4,81))
    p[0] *= 240
    p[2] = .2
    y = rng.normal(size=81)
    spec = [(0,0,1.,False),(0,1,.25,False),(0,1,.25,True),(2,3,.75,True)]
    labels = np.repeat(np.array(list('ABC')),27)
    v,n,counts = score.accumulate(y,p,labels,list('ABC'),spec,0,chunk=2)
    ref = score.confidence(p)
    raw = np.array([p[0],.25*p[0]+.75*p[1],.25*ref[0]+.75*ref[1],.75*ref[2]+.25*ref[3]])
    losses,truth,baseline = score.existing.block(y,raw)
    np.testing.assert_allclose(v,np.stack([losses[labels==c].sum(0) for c in 'ABC']))
    np.testing.assert_allclose(n,np.array([truth[labels==c].sum() for c in 'ABC']))
    assert counts==baseline
    with pytest.raises(ValueError):
        score.accumulate(y,p,labels,list('AB'),spec,0)
