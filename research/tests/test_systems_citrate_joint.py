import numpy as np
import pytest

from scripts import systems_citrate_joint as isotope


def sample():
    rng = np.random.default_rng(42)
    donors = np.repeat(np.arange(8),3)
    tumor = np.arange(len(donors))%3!=0
    def profile(width):
        return rng.dirichlet([18.]+[1.]*(width-1),len(donors))
    x = np.column_stack((profile(4),profile(5),profile(7)[:,0]))
    extra = [profile(w) for w in (4,5,6)]
    return donors,tumor,x,profile(6),extra,profile(7)[:,1:]


def test_survivor_update_matches_nested_sums_and_ignores_missing():
    _,_,x,g,extra,_ = sample()
    prior,transfer,signals = isotope.templates(x,g,extra,4)
    projected = isotope.condition(prior,transfer,signals)
    for i,base in enumerate(prior):
        table = transfer[i]*base[:,None]
        expected = table[:,0].copy()
        weight = 1.-table[:,0].sum()
        for j in range(1,6):
            expected += weight*signals[i,j]/sum(signals[i,1:])*table[:,j]/sum(table[:,j])
        np.testing.assert_allclose(projected[i],expected,atol=2.e-15)
    missing = np.zeros_like(g)
    missing[:,0] = 1.
    np.testing.assert_equal(prior,isotope.condition(prior,transfer,missing))
    np.testing.assert_allclose(projected.sum(1),1.,atol=1.e-14)
    # No positive product can gain a label or lose more than one.
    row,col = np.nonzero(transfer.sum(0))
    assert set(row+1-col)=={0,1}


def test_paired_model_is_invariant_to_masked_tumors_and_sums_to_fixed_mass():
    d,k,x,g,extra,y = sample()
    m = 1.-x[:,9]
    y = m[:,None]*y/y.sum(1,keepdims=True)
    context = isotope.contexts(x,g,extra,d,k,y)
    masked = y.copy()
    masked[k] = np.nan
    second = isotope.contexts(x,g,extra,d,k,masked)
    for left,right in zip(context,second,strict=True):
        np.testing.assert_array_equal(left,right)
    rng = np.random.default_rng(71)
    estimates = rng.dirichlet(np.ones(6),(k.sum(),6))*m[k,None,None]
    held = d[k]==3
    training = estimates.copy()
    training[held] = np.nan
    truth = y[k].copy()
    truth[held] = np.nan
    pred,info = isotope.predict(d[k],training,estimates,truth,context,held)
    assert pred.shape==(9,2,6) and pred.min()>=0 and np.isfinite(pred).all()
    np.testing.assert_allclose(pred.sum(2),np.tile(m[k][held],(9,1)),atol=1.e-12)
    assert info['replay']<1.e-7 and info['gradient']<1.e-8
    indices = np.flatnonzero(~held)
    estimates[indices] *= 100.
    np.testing.assert_allclose(isotope.predict(d[k],training,estimates,truth,context,held)[0],
                               pred,rtol=0.,atol=1.e-13)
    with pytest.raises(ValueError):
        isotope.predict(d[k],training,estimates,y[k],context,held)
    with pytest.raises(ValueError):
        isotope.predict(d[k],estimates,estimates,truth,context,held)


def test_update_vanishes_for_forward_consistent_evidence():
    _,_,x,g,extra,_ = sample()
    base,transfer,_ = isotope.templates(x,g,extra,4)
    observed = np.einsum('nk,nkj->nj',base,transfer)
    np.testing.assert_allclose(isotope.condition(base,transfer,observed),base,atol=1.e-14)
