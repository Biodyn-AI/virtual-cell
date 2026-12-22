import numpy as np
from scripts import systems_protein_gradients as m


def test_solution_matches_augmented_least_squares():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(4,24,7))
    y = rng.normal(size=(4,24))
    h = x.transpose(0,2,1)@x
    b = (x.transpose(0,2,1)@y[...,None])[...,0]
    precision = h.mean(0)+.035*np.eye(7)
    for multiplier in [0.,.25,1.,4.]:
        extra = np.linalg.solve(np.linalg.cholesky(precision),h-h.mean(0))
        offset = np.linalg.solve(np.linalg.cholesky(precision),(b-b.mean(0)).T).T
        a = np.vstack([x.reshape(-1,7),np.sqrt(.035*4)*np.eye(7),np.sqrt(multiplier)*extra.reshape(-1,7)])
        c = np.r_[y.ravel(),np.zeros(7),np.sqrt(multiplier)*offset.ravel()]
        expected = np.linalg.lstsq(a,-c,rcond=None)[0]
        np.testing.assert_allclose(m.solve(h,b,multiplier,False),expected,atol=2.e-13)


def test_identical_labs_cannot_change_coefficients():
    h = np.tile(np.diag([.01,.04,.5]),(4,1,1))
    b = np.ones((4,3))
    np.testing.assert_array_equal(m.solve(h,b,1.,False),m.solve(h,b,0.,False))


def test_target_cancels_from_design_and_weights():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(326,24))
    y = rng.normal(size=24)
    altered = x.copy()
    altered[np.r_[0:215,285:291]] -= y
    for mode in m.MODES:
        a,t = m.transform(mode)
        np.testing.assert_allclose(t.T@altered,t.T@x,rtol=0.,atol=3.e-15)
        np.testing.assert_allclose(a@altered,a@x-y,rtol=0.,atol=3.e-15)
        assert not np.any(t[286:288]) and not t[289].any()
        assert t.shape[1]=={'prior_only':285,'no_terms':288}.get(mode,303)


def test_strict_attribution():
    def case():
        return dict(gain=.1,omissions=[.05,.05],absolute={size:{'97.5':[.01,.02]} for size in (16384,65536)})
    scores = {site:{k:case() for k in m.REQUIRED} for site in m.prior.SITES}
    assert m.decision(scores)['attribution']['qualifies']
    scores['Stanford'][m.REQUIRED[-1]]['absolute'][65536]['97.5'] = [-.1,-.01]
    assert m.decision(scores)['qualifies'] and not m.decision(scores)['attribution']['qualifies']


def test_previous_field_not_truncated():
    methods = [str(i) for i in range(270)] + m.NAMES
    methods[:20] = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    names,spec,groups = m.fields(methods)
    assert len(names)==114955
    assert len(groups['previous'])==109215 and len(groups['public'])==590
    assert len(groups['full'])==114954 and not np.any(spec[groups['eligible'],:2]==270)


def test_gradients_reduce_dispersion_under_synthetic_shift():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4,326,30))*.06
    w,metrics = m.fit(a@a.transpose(0,2,1),np.ones(4))
    assert w.shape==(7,326)
    assert metrics['gradient']['dispersion']<metrics['ridge']['dispersion']
