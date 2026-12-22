"""951 independent odds-free response geometry and competitor assembly."""
import numpy as np
import pytest
from scripts import systems_growth_geometry_score as scorer
from scripts import systems_growth_geometry_verify as audit


def test_identical_comparisons():
    from test_systems_growth_geometry_score import labels
    choices=labels()
    names,ix=scorer.mix(choices)
    fields=scorer.groups(ix,choices)
    actual,members,groups=audit.field(choices)
    assert names==actual and list(fields)==audit.KEYS
    assert all(set(m)==set(pair) for m,pair in zip(members,ix,strict=True))
    for k,j in zip(groups,fields.values(),strict=True):
        np.testing.assert_array_equal(k,j)


def test_separate_numerical_check():
    rng = np.random.default_rng(951)
    x = rng.uniform(-20,110,size=(11,2,3))
    q = rng.uniform(-20,110,size=(8,2,3))
    y = rng.normal(45,50,(11,3,3))
    start = rng.normal(10,20,len(q))
    expected = scorer.src.local(x,y,q,start)
    verified = audit.recover(x,y,q,start)
    np.testing.assert_allclose(verified,expected,rtol=0.,atol=1.e-10)
    y[:,2,0] -= 40
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(verified,scorer.src.local(x,y,q,start))
