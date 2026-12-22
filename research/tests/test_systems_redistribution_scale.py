import numpy as np
import pytest

from scripts import systems_redistribution_scale as scale


@pytest.mark.parametrize('r',[2,3])
def test_against_all_breakpoints_and_chromosome_draws(r):
    rng = np.random.default_rng(349)
    y = rng.integers(-5,6,(24,r)).astype(float)
    p = rng.integers(-8,9,y.shape).astype(float)
    g = np.arange(len(y))%4
    draws = np.vstack([np.ones(4),np.eye(4),rng.multinomial(4,[.25]*4,size=40)])
    factor,loss = scale.optimum(y,p,g,draws)
    valid = p!=0.
    choices = np.unique(np.maximum(0.,np.r_[0.,y[valid]/p[valid]]))
    errors = abs(y[None]-choices[:,None,None]*p[None]).mean(-1)
    for i,w in enumerate(draws):
        expected = np.min(errors@w[g]/w[g].sum())
        assert factor[i]>=0.
        assert np.isclose(loss[i],expected)
        assert np.isclose(np.average(abs(y-factor[i]*p).mean(1),weights=w[g]),expected)
    alpha,duplicate = scale.optimum(y,.5*p,g,draws)
    np.testing.assert_array_equal(alpha,2*factor)
    np.testing.assert_array_equal(duplicate,loss)


def test_discard_or_amplify_and_local_zero_support():
    y = np.array([[2.,2.],[1.,1.]])
    p = np.array([[-1.,-1.],[0.,0.]])
    g,w = np.arange(2),np.eye(2)
    a,l = scale.optimum(y,p,g,w)
    np.testing.assert_array_equal(a,[0.,0.])
    np.testing.assert_array_equal(l,[2.,1.])
    a,l = scale.optimum(y,-p,g,w)
    np.testing.assert_array_equal(a,[2.,0.])
    np.testing.assert_array_equal(l,[0.,1.])
    np.testing.assert_array_equal(scale.optimum(y,0.*p,g,w)[0],[0.,0.])
    with pytest.raises(ValueError):
        scale.optimum(y,p,g,w*0.)
    with pytest.raises(ValueError):
        scale.optimum(y,p.T[:1],g,w)


def test_competing_error_and_ties_recomputed_per_draw():
    sums = np.array([[0.,2.,1.,3.],[2.,0.,1.,3.]])
    draws = np.array([[1.,1.],[1.,0.],[0.,1.]])
    n = np.array([1.,2.])
    np.testing.assert_allclose(scale.strongest(sums,draws,n,[0,1,2]),[2/3,0.,0.])


@pytest.mark.parametrize('r',[2,3])
def test_synthetic_panel_identifies_wrong_direction_and_exact_scale(r):
    rng = np.random.default_rng(42)
    raw = rng.integers(1,100,size=(160,2,2,r))
    chrom = np.arange(len(raw))%8
    folds = chrom%4
    y,_ = scale.trial.external.targets(raw,folds,.1)
    names = scale.trial.METHODS
    bank = np.zeros((len(names),*y.shape))
    bank[names.index('transport_median')] = 4.*y
    bank[names.index('transport_shrunk')] = 2.*y
    bank[names.index('transfer_reliability')] = -y
    sums = np.stack([abs(y-bank)[:,chrom==c].mean(2).sum(1) for c in np.unique(chrom)])
    spec = {name:{'unrestricted':[names.index('688.zero')]} for name in scale.CANDIDATES}
    packet = dict(predictions=bank,chromosome=chrom,groups=folds)
    totals = dict(sums=sums,chromosomes=np.arange(8),counts=np.full(8,20))
    check = scale.analyze(packet,raw,totals,spec,.1)
    assert check['transport_median']['multiplier']['observed']==.25
    assert check['transport_median']['minimum_error']['observed']==0.
    assert check['transport_median']['equivalent_shrunk_multiplier']['observed']==.5
    assert check['transfer_reliability']['multiplier']['observed']==0.
    assert abs(check['transfer_reliability']['gain_over_null_pct']['observed'])<1.e-10
