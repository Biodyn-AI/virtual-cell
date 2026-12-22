import numpy as np
import pytest
from scripts import systems_cd4_paired_limit as m


def test_incompatible_pair_of_constraints():
    left = np.array([[[-1.,2.],[-1.,2.]]])
    right = left[:,:,::-1]
    for fixed in [True,False]:
        for first,second,expected in [(left,right,True),(left,left,False)]:
            proof = m.combine(first,second,fixed)
            assert proof['excluded']==expected
            assert np.isclose(sum(proof['mass']),1.)
            assert np.isclose(sum(proof['site_mass']),1.)
            assert np.isclose(proof['slack'],1. if expected else -2.)
            assert abs(m.recheck(first,second,proof,fixed)-proof['slack'])<1.e-9


def test_fixed_rule_is_stricter_and_changing_witness_detected():
    a = np.array([[[-1.,2.],[2.,-1.]]])
    proof = m.combine(a,a,True)
    assert proof['excluded']
    assert not m.combine(a,a,False)['excluded']
    proof['slack'] += .001
    with pytest.raises(ValueError):
        m.recheck(a,a,proof,True)


def test_partial_sums_agree_with_literal_trim():
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(173,2,13))
    order = rng.permutation(len(rows))
    got = m.trim(rows,order,3)
    for k,n in enumerate([173,86,43,21]):
        vals = rows[order[:n]]
        expected = (vals.sum(0)-np.sort(vals,axis=0)[-3:].clip(0).sum(0))/n
        np.testing.assert_allclose(got[k],expected,atol=2.e-15)
