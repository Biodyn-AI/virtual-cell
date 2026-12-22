"""956. Independent comparisons and reconstruction of patterns."""
import numpy as np
from scripts import systems_growth_covariance_score as scorer
from scripts import systems_growth_covariance_verify as audit


def test_match_indices():
    from test_systems_growth_covariance_score import labels
    choices=labels()
    names,ix,fields=scorer.field(choices)
    actual,members,groups=audit.field(choices)
    assert names==actual and list(fields)==audit.KEYS
    assert all(set(m)==set(pair) for m,pair in zip(members,ix,strict=True))
    for k,j in zip(groups,fields.values(),strict=True):
        np.testing.assert_array_equal(k,j)


def test_separate_conditional_solver():
    rng = np.random.default_rng(42)
    x = rng.normal(3,18,(150,23,9))
    x[::4,1] = np.nan
    i,j = np.arange(15),np.arange(15,23)
    values = rng.normal(5.,15.,(15,9))
    direct = rng.normal(size=len(j))
    for mode in range(5):
        history = x[:,:,4:5] if mode==0 else x
        fitted = scorer.src.basis(history)
        expected = scorer.src.apply(fitted,values,i,j,direct,mode)
        verified = audit.recover(audit.fit(history),values,i,j,direct,mode)
        np.testing.assert_allclose(verified,expected,rtol=0.,atol=2.e-9)
