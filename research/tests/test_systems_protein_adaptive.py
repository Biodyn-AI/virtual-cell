import numpy as np
import pytest
from scipy.optimize import minimize
from scripts import systems_protein_adaptive as adapt
from scripts import systems_protein_ceiling as baseline


def test_transfer_matches_literal_averaging():
    rng=np.random.default_rng(311)
    q=rng.normal(size=(11,5))
    x=rng.normal(size=(9,5))
    a=rng.normal(size=(11,6))
    b=rng.normal(size=(9,6))
    prediction=adapt.backward(q,x,a,.45)
    distances=np.array([[np.linalg.norm(r-t)**2 for t in x] for r in q])
    weights=np.exp(np.maximum(-50,-distances/(2*.45**2)))
    expected=np.stack([sum(c*v for c,v in zip(w,a))/sum(w) for w in weights.T])
    np.testing.assert_allclose(prediction,expected,rtol=0.,atol=1.e-13)
    mapped,support=adapt.forward(weights,b,2.)
    np.testing.assert_allclose(mapped,np.stack([sum(c*v for c,v in zip(row,b))/(sum(row)+2) for row in weights]))
    np.testing.assert_allclose(support,weights.sum(1)/(weights.sum(1)+2))


def examples():
    rng=np.random.default_rng(878)
    names=list(dict.fromkeys([*adapt.ANCHOR,*[k for family in adapt.FAMILIES for k in family]]))
    visible=[rng.poisson(2,size=(156,5)) for _ in range(3)]
    y=[rng.poisson(4,size=(128,6)) for _ in range(3)]
    estimates=[rng.random((len(names),28,6)) for _ in range(3)]
    return names,visible,y,estimates


def test_anchor_excludes_adaptive_forecasts_and_reference_packet_is_only_128():
    labels,x,y,p=examples()
    k=labels.index('conditional_no_y')
    a=adapt.anchor(labels,p[0])
    p[0][k]=np.nan
    np.testing.assert_array_equal(adapt.anchor(labels,p[0]),a)
    with pytest.raises(ValueError):
        adapt.prepare(x[0],np.vstack([y[0],y[0]]),a)


def test_no_person_and_no_peer_are_channel_specific_and_centered():
    labels,x,y,p=examples()
    def design():
        entries=[adapt.prepare(u,t,adapt.anchor(labels,r)) for u,t,r in zip(x,y,p)]
        return adapt.design(entries,0,labels,p[0])
    z,groups=design()
    assert z.shape[:2]==(28,6)
    np.testing.assert_allclose(z.mean(0),0.,atol=2.e-15)
    y[0]=y[0][::-1]
    other,_=design()
    np.testing.assert_allclose(z[:,:,groups['adaptive_no_person']],other[:,:,groups['adaptive_no_person']])
    assert np.max(abs(z-other))>.01
    y[1]=y[1][::-1]
    changed,_=design()
    np.testing.assert_allclose(changed[:,:,groups['adaptive_no_peers']],other[:,:,groups['adaptive_no_peers']])
    assert np.max(abs(changed-other))>.001
    assert len(set(groups['adaptive_joint']) - set(groups['adaptive_shuffled']))>0


def test_held_group_excluded_from_all_features_and_selection():
    labels,x,y,p=examples()
    q=adapt.prepare(x[0],y[0],adapt.anchor(labels,p[0]))
    with pytest.raises(ValueError):
        adapt.design([q],0,labels,p[0])
    with pytest.raises(ValueError):
        adapt.design([q,q],0,labels,p[0][:-1])


def test_profiled_linear_fit_equals_direct_quadratic_with_all_weights():
    # The naive problem optimizes the full concatenated vector and an epigraph.
    rng=np.random.default_rng(885)
    x=rng.normal(size=(4,400,7))
    x[:,:,:4]+=x[:,:,4:5]
    g=x.transpose(0,2,1)@x/400
    for robust in (True,False):
        def loss(u):
            return np.einsum('i,sij,j->s',u,g,u)+adapt.PENALTY*np.sum(u[4:]**2)
        def margin(v):
            values=loss(v[:-1])
            return v[-1]-(values if robust else values.mean())
        ref=minimize(lambda v:v[-1],np.r_[np.full(4,.25),np.zeros(3),2.],method='SLSQP',
                     bounds=[(0.,1.)]*4+[(None,None)]*4,
                     constraints=[dict(type='eq',fun=lambda v:v[:4].sum()-1.),
                                  dict(type='ineq',fun=margin)],options=dict(ftol=1e-12,maxiter=300))
        assert ref.success
        w,proof=adapt.profile(g,4,robust)
        np.testing.assert_allclose(w,ref.x[:-1],atol=2.e-5,rtol=0)
        assert abs(proof['upper']-ref.fun)<1e-7
        assert proof['upper']-proof['lower']<1e-7
        if not robust:
            np.testing.assert_allclose(proof['dual'],.25)


def test_empty_correction_reproduces_earlier_shared_optimum():
    rng=np.random.default_rng(884)
    x=rng.normal(size=(4,200,7))
    g=x.transpose(0,2,1)@x/200
    w,proof=adapt.profile(g,7,True)
    _,_,_,expected=baseline.optimum(g[:,None],False)
    assert abs(proof['upper']-expected)<1e-7
    assert np.isclose(w.sum(),1)


def test_unconstrained_ridge_equals_anchor_residual_regression():
    rng=np.random.default_rng(879)
    x=rng.normal(size=(4,100,8))
    g=x.transpose(0,2,1)@x/100
    a=np.r_[.4,.6,np.zeros(6)]
    fit=adapt.ridge(g,5,a)
    X=np.vstack(x)
    residual=X@a
    X[:,:5]-=residual[:,None]
    p=np.linalg.solve(X.T@X/len(X)+adapt.PENALTY*np.eye(8),-X.T@residual/len(X))
    np.testing.assert_allclose(np.vstack(x)@fit,X@p+residual,atol=1e-12)
    assert np.isclose(fit[:5].sum(),1.)
