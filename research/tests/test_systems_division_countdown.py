import numpy as np
from scipy.stats import multivariate_normal
from scripts import systems_division_countdown as m


def test_visible_countdown_and_pooled_path():
    # A split in bin one, with a four-step duration, is terminal twice,
    # preceded by progression then onset. A later split has less visible history.
    np.testing.assert_equal(m.paths('fixed')[:,0],[[4,4,3,2],[4,3,2,0],[3,2,0,0],[2,0,0,0]])
    np.testing.assert_equal(m.paths('active')[3,0],np.zeros(4))
    assert set(m.paths('active').flat)=={0,2}


def test_posterior_by_explicit_duration_enumeration():
    rng = np.random.default_rng(411)
    obs = rng.normal(size=(38,4,3))
    y = np.arange(38)%6
    for mode in ('fixed','joint','active','diagonal'):
        params = m.fit(obs,y,mode)
        means,covs,weights,base = params
        np.testing.assert_allclose(weights.sum(),1.)
        assert np.all(np.linalg.eigvalsh(covs)>0.)
        if mode=='diagonal':
            np.testing.assert_equal(covs,np.stack([np.diag(np.diag(c)) for c in covs]))
        values = np.array([multivariate_normal.pdf(obs[0],mu,cov) for mu,cov in zip(means,covs)])
        cls = [values[0].prod(),values[1].prod()]
        for choices in m.paths(mode):
            score = 0.
            for path,p in zip(choices,weights,strict=True):
                score += p*np.prod([values[z,t] for t,z in enumerate(path)])
            cls.append(score)
        raw = base*cls
        np.testing.assert_allclose(m.posterior(obs[:1],params,mode)[0],raw/raw.sum(),atol=2.e-12)


def test_missing_training_state_and_probability_extremes():
    rng = np.random.default_rng(720)
    obs = rng.normal(size=(48,4,5))
    params = m.fit(obs,np.zeros(48,int),'joint')
    q = m.posterior(1.e3*obs,params,'joint')
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(1),1.,atol=1.e-12)
    np.testing.assert_allclose(params[2],np.full(6,1./6))


def test_cutoff_observes_no_later_labels():
    h = np.r_[np.arange(2,46.5,.5),np.arange(48,72,2)]
    for cutoff in (24,36,48):
        train,test = m.windows(h,cutoff)
        assert h[train].max()+2==cutoff
        np.testing.assert_equal(h[test],np.arange(cutoff,cutoff+(12 if cutoff<48 else 24),2))


def test_elimination_agrees_with_dense_shared_and_local_slopes():
    rng = np.random.default_rng(413)
    x = [rng.normal(size=(k,8)) for k in (21,81,35)]
    y = [rng.normal(size=k) for k in (21,81,35)]
    matrix = np.zeros((137,32))
    left = 0
    for i,block in enumerate(x,1):
        right = left+len(block)
        matrix[left:right,:8] = matrix[left:right,8*i:8*(i+1)] = block
        left = right
    beta = np.linalg.solve(matrix.T@matrix+np.diag(np.repeat([8.,32.,32.,32.],8)),
                           matrix.T@np.concatenate(y)).reshape(4,8)
    np.testing.assert_allclose(m.slopes(x,y),beta[0]+beta[1:],atol=1.e-13)
