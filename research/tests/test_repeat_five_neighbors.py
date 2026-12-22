import numpy as np
import pytest
from scripts.repeat_five_neighbors import profile, neighbors, fit, METHODS, decision


def test_shape_constant_marker_and_analytic_correlations():
    rng=np.random.default_rng(515)
    x=rng.integers(30,size=(128,5))
    y=np.column_stack([x,np.zeros(128)])
    p=profile(x,y)
    assert p.shape==(6,23) and np.isfinite(p).all()
    np.testing.assert_array_equal(p[5,15:],[0,0,1,0,0,0,0,0])
    np.testing.assert_allclose(np.diag(p[:5,18:]),1.)
    np.testing.assert_array_equal(profile(x[::-1],y[::-1]).round(10),p.round(10))
    with pytest.raises(ValueError):
        profile(x[:-1],y)


def test_counts_of_training_people_cannot_drive_uniform_weights():
    features=np.ones((7,6,23))
    lab=np.array([0,0,1,1,1,2,2])
    weights=neighbors(features[:5],features[5:],lab[:5])
    assert weights.shape==(7,2,6,5)
    np.testing.assert_allclose(weights.sum(3),1.)
    np.testing.assert_allclose(weights[:,:,:,:2].sum(3),.5)
    np.testing.assert_allclose(weights[:,:,:,2:].sum(3),.5)


def test_direct_distances_rotation_and_cohort():
    rng=np.random.default_rng(4)
    x=rng.random((8,6,23))
    labs=np.array([0,0,0,1,1])
    w=neighbors(x[:5],x[5:],labs)
    np.testing.assert_array_equal(w[5],np.roll(w[0],-1,axis=0))
    np.testing.assert_allclose(w[6,0],w[6,1])
    for i,k in np.ndindex(3,6):
        d=(x[5+i,k]-x[:5,k])/np.maximum(x[:5,k].std(0),.05)
        cost=sum((a**2).mean(1) for a in [d[:,:15],d[:,15:18],d[:,18:]])/3
        expected=np.exp(-cost)/np.array([3,3,3,2,2])
        np.testing.assert_allclose(w[0,i,k],expected/expected.sum(),atol=1.e-12)


def test_no_held_outcomes_or_normalization_leakage():
    rng=np.random.default_rng(9)
    x=rng.normal(size=(11,6,23))
    z=rng.normal(size=(11,6,9,10))
    grams=z@z.swapaxes(-1,-2)
    labs=np.arange(11)%3
    coeff,metrics=fit(grams,x,labs,2)
    assert len(set(METHODS))==8 and coeff.shape==(3,8,6,9)
    assert coeff.min()>=0 and metrics['gap']<1.e-9
    np.testing.assert_allclose(coeff.sum(-1),1.)
    grams[labs==2]=np.nan
    altered,report=fit(grams,x,labs,2)
    np.testing.assert_array_equal(coeff,altered)
    assert report==metrics
    with pytest.raises(ValueError):
        fit(grams,x,labs,1)
    np.testing.assert_allclose(coeff[:,0],np.broadcast_to(coeff[0,0],(3,6,9)))
    np.testing.assert_allclose(np.roll(coeff[:,-1],-1,axis=0),coeff[:,4],atol=1.e-11)


def test_guard_against_moving_to_a_second_competition_on_unclear_gains():
    def item():
        return {k:dict(interval97_5=[.002,.01],leave_one_gain=[.004,.003]) for k in
                ('full','full_65536','neighbors_uniform','neighbors_rotated','neighbors_cohort')}
    records={s:item() for s in 'ABC'}
    assert decision(records)['advance']
    records['A']['full_65536']['interval97_5'][0]=-.01
    records['B']['full']['leave_one_gain'][0]=-.01
    assert not decision(records)['advance'] and decision(records)['contribution']
    records['C']['neighbors_cohort']['interval97_5']=[-.1,-.01]
    assert not decision(records)['contribution']


def test_repeated_fits_are_identical_with_full_width_and_redundant_forecasts():
    rng=np.random.default_rng(539)
    z=rng.normal(size=(24,6,120,21))*.05+1.
    z[:,:,-1]=z[:,:,0]
    gram=z@z.swapaxes(-1,-2)/21
    labs=np.repeat(np.arange(6),4)
    profiles=rng.normal(size=(24,6,23))
    original,meta=fit(gram,profiles,labs,0)
    for offset in range(3):
        scratch=np.empty(gram.size+offset)
        altered=scratch[offset:].reshape(gram.shape)
        altered[:]=gram
        altered[:4]=np.nan
        repeat,other=fit(altered,profiles,labs,0)
        np.testing.assert_array_equal(original,repeat)
        assert meta==other


def test_costs_use_consistent_training_order_for_different_layouts():
    from scripts.repeat_five_neighbors import weighted_cost
    rng=np.random.default_rng(81539)
    rows=rng.uniform(size=(121,6,9,9))
    weights=rng.dirichlet(np.ones(len(rows)),size=6)
    expected=np.zeros((6,9,9))
    for j,row in enumerate(rows):
        expected+=weights[:,j,None,None]*row
    for layout in (rows,rows.swapaxes(0,1).copy().swapaxes(0,1)):
        np.testing.assert_array_equal(weighted_cost(weights,layout),expected)
