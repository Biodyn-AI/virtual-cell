import numpy as np
from scipy.stats import poisson

from scripts.repeat_five_pattern import (
    BITS, ORDER, W, gamma_laws, probabilities, tilt, align, parameters, project,
    moment, apply, features, fit, BASE, MODELS,
)
from scripts.repeat_pattern_target import product


def test_common_intensity_preserves_state_but_can_change_associations():
    rates = np.ones((1,11))
    rates[0,5:] = np.arange(1,7)
    query = np.ones((4,5))
    cut = np.arange(6)
    joint,independent = gamma_laws(query,rates,np.ones(1),cut,nodes=48)
    np.testing.assert_allclose(joint.sum(1),1.,atol=1.e-13)
    np.testing.assert_allclose(independent,product(independent@BITS),atol=1.e-13)
    assert (joint[0]@(BITS[:,0]*BITS[:,1]))>(joint[0]@BITS[:,0])*(joint[0]@BITS[:,1])
    from scipy.stats import gamma
    intensity=gamma.ppf((np.arange(48)+.5)/48,9,scale=1/9)
    exact=np.array([product(poisson.sf(cut,rates[:,5:]*s))[0] for s in intensity]).mean(0)
    np.testing.assert_allclose(joint[0],exact,atol=1.e-14)
    np.testing.assert_allclose(probabilities(joint@BITS),product(joint@BITS),atol=1.e-14)


def test_tilting_preserves_ties_and_constant_cases():
    ref=np.tile(np.repeat([0,2],64)[:,None],(1,6))
    pred=np.tile(np.array([.25,.375,.5,.625,.75])[:,None],(1,6))
    target=tilt(ref,np.zeros(6),pred)
    np.testing.assert_allclose(target[:,0],[.0001,.25,.5,.75,.9999],atol=1.e-8)
    np.testing.assert_allclose(tilt(np.zeros_like(ref),np.zeros(6),pred),.0001)
    prior=np.full(64,1/64)
    adjusted=align(prior,target)
    np.testing.assert_allclose(adjusted,product(target),atol=1.e-12)


def test_walsh_projections_and_brier_identity():
    rng=np.random.default_rng(42)
    np.testing.assert_allclose(W.T@W,np.eye(64),atol=1.e-12)
    cells=project(rng.normal(size=(130,64)))
    np.testing.assert_allclose(cells.sum(1),1.)
    assert cells.min()>=0 and np.all(ORDER==BITS.sum(1))
    independent=product((cells@BITS).clip(0,1))
    np.testing.assert_allclose(((cells-independent)@W)[:,ORDER<=1],0.,atol=1.e-12)
    np.testing.assert_allclose(np.square(cells-independent).sum(1),
                               np.square((cells-independent)@W).sum(1))


def test_leave_entire_site_out_and_recover_all_metrics():
    rng=np.random.default_rng(42)
    p=rng.dirichlet(np.ones(64),size=(len(BASE),60))
    codes=rng.integers(64,size=60)
    g=moment(p,codes)
    assert g.shape==(6,len(BASE)+1,len(BASE)+1)
    for k in range(len(BASE)):
        contrast=np.eye(len(BASE)+1)[k]-np.eye(len(BASE)+1)[-1]
        loss=np.square(p[k]-np.eye(64)[codes]).sum()/len(codes)
        np.testing.assert_allclose(contrast@g.sum(0)@contrast,loss)
    weights=parameters({'A':g,'B':g,'C':g*np.nan},'C')
    other=parameters({'A':g,'B':g},None)
    np.testing.assert_array_equal(weights,other)
    assert len(BASE)==26 and len(MODELS)==8
    predictions=apply(p,weights)
    assert predictions.shape==(8,60,64)
    np.testing.assert_allclose(predictions.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(predictions[-2]@BITS,predictions[-1]@BITS,atol=1.e-12)


def test_reference_feature_scaling_and_constant_target():
    rng=np.random.default_rng(42)
    x=rng.poisson(1.5,size=(168,5))
    z=features(x)
    assert z.shape==(168,15)
    np.testing.assert_allclose(z[:128,:5].mean(0),0.,atol=1.e-13)
    np.testing.assert_allclose(z[:,5:10].mean(0),0.,atol=1.e-13)
    family=fit(z[:128],np.zeros(128,dtype=int),trees=2)
    laws=family(z[128:])
    assert laws.shape==(7,40,64)
    np.testing.assert_allclose(laws[:,:,0],1.)
    alt=fit(z[:128],np.arange(128)%5,trees=2)(z[128:])
    np.testing.assert_allclose(alt.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(alt[:-1,:,5:],0.)
