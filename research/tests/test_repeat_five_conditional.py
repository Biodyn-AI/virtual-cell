import numpy as np
from scipy.special import softmax
from scripts.repeat_five_joint import fit
from scripts.repeat_five_conditional import objective, basis, visible, fit_gate, predict_direct, METHODS, fits


def test_gate_gradient_penalties_and_centering():
    rng=np.random.default_rng(433)
    x=rng.normal(size=(90,5))
    ids=np.arange(len(x))%3
    a,penalty=basis(x,ids,3)
    assert a.shape==(90,23)
    np.testing.assert_array_equal(penalty,[2]*3+[4]*5+[12]*15)
    np.testing.assert_array_equal(a[:,:3].sum(1),1)
    np.testing.assert_array_equal(a[:,8:13],x*x)
    np.testing.assert_array_equal(a[:,13],x[:,0]*x[:,1])
    target=softmax(rng.normal(size=(90,8)),axis=1)
    coeff=rng.standard_normal(23*8)*.1
    direction=rng.normal(size=coeff.shape)
    f=lambda w:objective(w,a,penalty,target)
    _,g=f(coeff)
    exact=(f(coeff+1.e-6*direction)[0]-f(coeff-1.e-6*direction)[0])/2.e-6
    assert abs(exact-g@direction)<1.e-6
    w,stationarity=fit_gate(a,penalty,target,None)
    assert stationarity<.001 and np.abs(w.sum(1)).max()<1.e-9
    np.testing.assert_allclose(basis(x,ids,3,global_only=True)[0][:,0],1.)
    assert basis(x,ids,3,linear=True)[0].shape==(90,8)


def test_controlled_initialization_and_update_decompose_the_two_prior_fits():
    rng=np.random.default_rng(408)
    x=rng.normal(size=(420,5))
    ids=np.r_[np.repeat([0,1],128),np.repeat([0,1],[80,84])]
    y=rng.normal(size=(256,6))
    v=rng.uniform(size=y.shape)
    for mode,supervised in [('both',False),('reference',True)]:
        check=fit(x,ids,y,v,steps=4,supervised=supervised)
        current=visible(x,ids,y,v,mode,steps=4)
        for a,b in zip(check,current,strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-13)
    for first,second in [('both','centers'),('reference','updates')]:
        u=visible(x,ids,y,v,first,steps=0)
        t=visible(x,ids,y,v,second,steps=0)
        # Both and centers use the same assignments. The first parameter estimate differs
        # for the visible profile, but only measured examples supply outcome regressions.
        np.testing.assert_allclose(u[3],t[3],rtol=0.,atol=1.e-12)
    z=visible(x,ids,y,v,'balanced',steps=2)
    assert np.abs(z[0]-visible(x,ids,y,v,'updates',steps=2)[0]).max()>1.e-5


def test_direct_probabilities_and_normalized_ranks_on_ties():
    rng=np.random.default_rng(207)
    x=[rng.integers(0,8,(n,5)) for n in (141,150)]
    y=rng.integers(0,4,(2,128,6))
    y[:,:,3]=0
    forecasts,checks=predict_direct(x,y,steps=2)
    assert tuple(forecasts)==METHODS[:9]
    assert checks['stationarity']<.001
    for p in forecasts.values():
        for i,v in enumerate(p):
            assert v.shape==(len(x[i])-128,6)
            assert v.min()>=0 and v.max()<=1
            np.testing.assert_allclose(v.mean(0),.5,atol=1.e-12)
            np.testing.assert_allclose(v[:,3],.5,atol=1.e-12)
    assert np.max(abs(forecasts[METHODS[0]][0]-forecasts[METHODS[1]][0]))>1.e-8


def test_no_outcome_control_has_visible_only_gate():
    from scripts.repeat_five_conditional import conditional
    rng=np.random.default_rng(88)
    x=rng.normal(size=(256,5))
    ids=np.repeat([0,1],128)
    y=rng.normal(size=(256,6))
    v=rng.uniform(size=y.shape)
    before=conditional(x,ids,y,v,steps=2,no_y=True)[0]
    after=conditional(x,ids,-y[::-1],v,steps=2,no_y=True)[0]
    np.testing.assert_array_equal(before,after)
    assert np.abs(before-conditional(x,ids,y,v,steps=2)[0]).max()>1.e-4


def test_calibration_excludes_site_and_controls_are_nested():
    rng=np.random.default_rng(15)
    grams={}
    for s in ('one','two','three'):
        x=rng.normal(size=(240,113))
        grams[s]=x.T@x/len(x)
    w,info=fits(grams,'three')
    replay,_=fits(grams|{'three':np.full((113,113),np.nan)},'three')
    assert tuple(w)==METHODS[9:]
    for k,v in w.items():
        np.testing.assert_array_equal(v,replay[k])
        assert info[k]['gap']<1.e-9 and v.shape==(112,)
        assert np.all(v[[93,100,101]]==0.)
    assert np.flatnonzero(w['conditional'][102:]).tolist()==[0,4]
    assert np.flatnonzero(w['conditional_alone'][102:]).tolist()==[4]
