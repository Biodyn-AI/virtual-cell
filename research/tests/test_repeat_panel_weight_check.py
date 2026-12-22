"""Synthetic quadratic-loss checks for the retrospective mixing analysis."""
import numpy as np
from scripts.repeat_panel_weight_check import blend, optimum, distances, gram, fit_simplex


def test_reconstruct_counterfactual_forecasts_and_mixing_weight():
    rng = np.random.default_rng(42)
    a,b,y = rng.random((3,4,7,9))
    loss = lambda f: np.mean((f-y)**2,axis=-1)
    left,right,half = loss(a),loss(b),loss((a+b)/2)
    d = distances(left,right,half)
    np.testing.assert_allclose(d, np.mean((a-b)**2,axis=-1))
    w = rng.random(7)
    np.testing.assert_allclose(blend(left,right,d,w),loss((1-w[:,None])*a+w[:,None]*b))
    np.testing.assert_allclose(optimum(left,right,d),np.clip(
        np.sum((y-a)*(b-a),axis=-1)/np.sum((b-a)**2,axis=-1),0,1))
    assert optimum(1.,1.,0.) == .5


def test_all_moments_recover_true_optimum_and_transfer_without_target_fit():
    forecasts = np.array([[0.,0.],[1.,0.],[0.,1.]])
    target = np.array([.3,.5])
    errors = forecasts-target
    singles = (errors**2).sum(1)
    i,j = np.triu_indices(3,1)
    pairs = ((errors[i]+errors[j])**2).sum(1)/4
    matrix = gram(singles,pairs)
    np.testing.assert_allclose(matrix,errors@errors.T,atol=1e-14)
    w = fit_simplex(matrix)
    np.testing.assert_allclose(w,[.2,.3,.5],atol=1e-5)
    new = forecasts - [0.,1.]
    np.testing.assert_allclose(w@(new@new.T)@w,.34,atol=1e-5)


def test_forecast_only_projection_is_outcome_invariant_and_measures_raw_affine_loss():
    from scripts.repeat_panel_weight_check import projection
    rng = np.random.default_rng(42)
    a,b,p = rng.random((3,12,30))
    expected = ((p-b)*(a-b)).sum(-1)/((a-b)**2).sum(-1)
    for y in (rng.random((12,30)),np.zeros((12,30))):
        loss = lambda f: ((f-y)**2).mean(-1)
        slope,error = projection(loss(b),loss(a),loss(p),loss((a+b)/2),
                                 loss((p+b)/2),loss((p+a)/2))
        np.testing.assert_allclose(slope,expected)
        gamma=.5-slope
        np.testing.assert_allclose(error(gamma),loss(p+gamma[:,None]*(a-b)))


def test_period_averaged_moments_are_equivalent_to_explicit_valid_mixtures():
    rng = np.random.default_rng(44)
    candidates=rng.normal(size=(4,6,9,10))
    singles=(candidates**2).mean(-1)
    i,j=np.triu_indices(9,1)
    pairs=(((candidates[:,:,i]+candidates[:,:,j])/2)**2).mean(-1)
    g=gram(singles,pairs)
    w=rng.dirichlet(np.ones(9),size=6)
    np.testing.assert_allclose(np.einsum('mi,nmij,mj->nm',w,g,w),
                               (np.einsum('mi,nmij->nmj',w,candidates)**2).mean(-1))


def test_adaptation_uses_only_source_losses_and_resamples_complete_donors():
    from scripts.repeat_panel_weight_check import adaptive_weights
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8,4))
    q = rng.normal(size=(5,4))
    line = (rng.random(8),rng.random(8),rng.random(8)+.5)
    draws = rng.integers(0,8,size=(10,8))
    counts = np.asarray([np.bincount(v,minlength=8)/8 for v in draws])
    weights = adaptive_weights(x,q,line,.001,counts)
    for row,draw in zip(weights,draws):
        expected = adaptive_weights(x[draw],q,tuple(v[draw] for v in line),.001)
        np.testing.assert_allclose(row,expected,atol=1e-10)
    assert np.all((0<=weights)&(weights<=1))


def test_pair_transfer_chooses_weights_from_source_only():
    from scripts.repeat_panel_weight_check import continuous_pairs
    names = ['a','b','a+b']
    source = np.array([.2**2,.8**2,.3**2])
    target = np.array([.7**2,.3**2,.2**2])
    stats,candidates = continuous_pairs(names,target[None,:],source)
    np.testing.assert_allclose(stats['source_best']['second_weight'],.2)
    np.testing.assert_allclose(candidates['a+b'],[.25])


def test_deployable_blends_match_analytical_donor_fits_without_query_labels(monkeypatch):
    from io import StringIO
    import json
    from scripts import repeat_panel_weight_check as check
    rng = np.random.default_rng(42)
    grid = np.unique(np.r_[np.arange(16),np.rint(np.geomspace(16,2048,49))]).astype(int)
    width = np.diff(np.log1p(grid))
    observations = []
    sites = {}
    for lab,n in [('Cambridge',4),('Oxford',8)]:
        scores = []
        for _ in range(n):
            p,a,b = np.sort(rng.random((3,12,7,64)),axis=-1)
            truth = rng.uniform(0,2000,size=(12,7,1)) <= grid[:-1]
            score = lambda f: np.mean((f-truth)**2 @ width)
            row = [score(f) for f in (p,a,b,(a+b)/2,(p+a)/2,(p+b)/2)]
            scores.append(row)
            # Duplicate each Cambridge donor once to obtain equal laboratory weights.
            observations.extend([row]*(8//n))
        sites[lab] = dict(previous_methods=[check.DEPTH,check.ADAPTED,check.BASE,
                         check.BASE+'+'+check.ADAPTED,check.ADAPTED+'+'+check.DEPTH,
                         check.BASE+'+'+check.DEPTH],previous_scores=scores)
    monkeypatch.setattr(check.gzip,'open',lambda *args,**kwargs:StringIO(json.dumps(dict(sites=sites))))
    spec = json.loads(json.dumps(check.fit_adaptive_blends()))
    # A separate query never enters calibration. An arbitrary zero reference
    # suffices to compute distances from scores for the comparison below.
    p,a,b = np.sort(rng.random((3,12,7,64)),axis=-1)
    observed = check.predict_adaptive_blends(p,a,b,spec)
    observations.append([np.mean((f*f)@width) for f in (p,a,b,(a+b)/2,(p+a)/2,(p+b)/2)])
    pd,ad,bd,ab,pa,pb = np.asarray(observations).T
    t,_ = check.projection(bd,ad,pd,ab,pb,pa)
    d = check.distances(pd,ad,pa)
    dab = check.distances(ad,bd,ab)
    z = np.column_stack((np.log(d),np.log(dab),t,np.log(check.distances(pd,bd,pb)-t*t*dab)))
    for penalty in (.001,.005):
        w = check.adaptive_weights(z[:-1],z[[-1]],(pd[:-1],ad[:-1],d[:-1]),penalty)[0]
        assert 0<w<1
        cdf = observed[f'ridge_mix_{penalty:g}']
        assert cdf.dtype==np.float32 and np.diff(cdf).min()>=0
        np.testing.assert_allclose(cdf,(1-w)*p+w*a,atol=1e-7,rtol=0.)
    for name,cdf in check.predict_adaptive_blends(p,a,a,spec).items():
        intercept = spec[name]['coefficients'][0]
        np.testing.assert_allclose(cdf,(1-intercept)*p+intercept*a,atol=1e-7,rtol=0.)
    with np.testing.assert_raises(ValueError):
        check.predict_adaptive_blends(p,a,b[:1],spec)
    with np.testing.assert_raises(ValueError):
        check.predict_adaptive_blends(p,a,b[...,::-1],spec)
