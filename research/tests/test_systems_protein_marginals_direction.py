"""Test the loss-only diagnostic against participant-level forecast vectors."""
import numpy as np
import pytest
from scripts import systems_protein_marginals_direction as audit
from scripts import five_expected_rank as field


def test_recover_steps_from_mixtures():
    rng = np.random.default_rng(42)
    names = sorted({key for a,b in audit.PAIRS.values() for key in (a,b)})
    _,spec = field.field(names)
    err = rng.normal(size=(11,len(names),24,6))
    panel = np.array([field.losses(row,np.zeros((24,6)),spec).mean(0) for row in err])
    actual,alignment,worst = audit.components(panel,names)
    assert worst<1.e-13
    steps = {}
    for key,(a,b) in audit.PAIRS.items():
        initial = err[:,names.index(a)]
        d = err[:,names.index(b)]-initial
        steps[key] = d.ravel()
        benefit,size,gain = actual[key].T
        np.testing.assert_allclose(benefit,-2*(initial*d).mean((1,2)))
        np.testing.assert_allclose(size,(d*d).mean((1,2)))
        np.testing.assert_allclose(gain,((initial**2)-(initial+d)**2).mean((1,2)))
    x,y = steps['shift'],steps['calibrated']
    assert alignment==pytest.approx(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
    panel[0,len(names):] += .1
    with pytest.raises(AssertionError):
        audit.components(panel,names)


def test_interval_and_omissions():
    values = np.arange(1.,13.).reshape(4,3)
    counts = np.array([[4,0,0,0],[1,1,1,1],[0,2,2,0]])
    row = audit.describe(values,{3:counts})
    omitted = np.stack([np.delete(values,i,0).mean(0) for i in range(4)])
    np.testing.assert_allclose(row['omissions'],[omitted.min(0),omitted.max(0)])
    np.testing.assert_allclose(row['limits'][3],np.quantile(counts@values/4,[.0125,.9875],axis=0))
