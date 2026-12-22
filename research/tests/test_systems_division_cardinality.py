"""976. Check the joint image law against a literal sum over all label vectors."""
from itertools import product
import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import check_grad
from scripts import systems_division_cardinality as model


def enumerated(logits,thresholds):
    labels = np.array(list(product([0,1],repeat=len(logits))))
    bins = np.minimum(labels.sum(axis=1),3)
    weights = labels@logits+np.r_[0.,thresholds.cumsum()][bins]
    norm = logsumexp(weights)
    mass = np.exp(weights-norm)
    return mass@labels,np.bincount(bins,weights=mass,minlength=4),norm


def test_partition_and_marginals():
    generator = np.random.default_rng(108)
    for n in (1,2,3,7):
        for size in (1.,7.,20.):
            logits,shifts = generator.normal(0,size,n),generator.normal(0,size,3)
            expected = enumerated(logits,shifts)
            p,counts,logz = model.law(logits,np.array([0,n]),shifts[None,:])
            for a,b in zip((p,counts[0],logz[0]),expected,strict=True):
                np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-12)
            if n<3:
                assert not counts[0,n+1:].any()


def test_independence_and_isolation():
    logits = np.array([-6.,.2,1.3,1.3,-1.,-.7])
    idx = np.array([0,2,6])
    independent,_,_ = model.law(logits,idx,np.zeros((2,3)))
    np.testing.assert_allclose(independent,expit(logits))
    tilt = np.array([[0.,0.,0.],[1.,-2.,.5]])
    p,counts,_ = model.law(logits,idx,tilt)
    np.testing.assert_allclose(p[:2],independent[:2])
    np.testing.assert_allclose(p[2],p[3])
    assert np.max(abs(p[2:]-independent[2:]))>.01
    order = np.array([1,0,4,2,5,3])
    shuffled,reordered,_ = model.law(logits[order],idx,tilt)
    np.testing.assert_allclose(shuffled,p[order])
    np.testing.assert_allclose(reordered,counts)


def test_likelihood_gradient_and_fits():
    rng = np.random.default_rng(3)
    z = rng.uniform(.002,.6,(12,3))
    y = (rng.random(12)<.2).astype(float)
    f = np.tile([7,3,9],4)
    h = np.repeat([24,26],6)
    design = model.design(z[:,0],z[:,1:],f,h)
    for k,j in [(0,6),(1,3),(3,6)]:
        def cost(w):
            return model.objective(w,design,y,64.,k,j)
        val = rng.normal(0,.15,4+k*j)
        assert check_grad(lambda w:cost(w)[0],lambda w:cost(w)[1],val)<1.e-5
        fit = model.fit(design,y,64.,k,j)
        assert max(abs(cost(np.array(fit['coefficients']))[1]))<2.e-6
        assert cost(np.array(fit['coefficients']))[0]<=cost(np.zeros_like(val))[0]


def test_prediction_without_labels_and_correction_bounds():
    rng = np.random.default_rng(12)
    z = rng.uniform(.01,.8,(15,3))
    f = np.tile([7,3,9],5)
    h = np.repeat([24,46,48],5)
    y = np.array([0,0,1,1,0,0,1,0,0,0])
    anchor = np.array([.01,.5,.5,.02,.1])
    forecasts,models,counts = model.forecast(z[:,0],z[:,1:],f,h,y,anchor)
    assert forecasts.shape==(5,13) and len(models)==10
    assert np.all((forecasts>=0)&(forecasts<=1))
    assert np.max(abs(model.odds(forecasts[:,-1])-model.odds(anchor)))<=np.log(4)+1.e-12
    np.testing.assert_allclose(counts.sum(-1),1.)
    changed = z.copy()
    changed[10,0] *= .1
    later,trained,_ = model.forecast(changed[:,0],changed[:,1:],f,h,y,anchor)
    assert models==trained
    np.testing.assert_array_equal(later[1:3],forecasts[1:3])

def test_count_scores_weight_recordings_equally():
    from scripts.systems_division_cardinality_score import count_score
    # Recording 3 has two images. Recording 7 has one.
    f = np.array([3,3,7,3,3])
    h = np.array([48,48,48,50,50])
    y = np.array([0,1,1,0,0])
    base = np.tile([.5,.4,.1,0.],(3,1))
    joint = np.tile([.3,.6,.1,0.],(3,1))
    record = count_score(f,h,y,np.stack([base,joint]))
    expected = .75*np.log(.6/.4)+.25*np.log(.3/.5)
    np.testing.assert_allclose(record['gain'],expected,rtol=0.,atol=1.e-14)
    assert record['images']==3
