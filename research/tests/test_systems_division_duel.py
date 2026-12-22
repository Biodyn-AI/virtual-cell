import numpy as np
from scipy.optimize import approx_fprime
from scipy.special import expit
from scripts import systems_division_duel as m


def test_pairs_include_cross_class_in_each_image_only_and_sum_to_event_count():
    y = np.array([1,1,0,0,1,0,1],bool)
    p = np.array([.03,.15,.06,.02,.4,.7,.1])
    f = np.array([0,0,0,0,1,1,1])
    h = np.array([24,24,24,24,24,24,26])
    i,j,w = m.pairs(p,f,h,y,True)
    assert list(zip(i,j))==[(0,2),(0,3),(1,2),(1,3),(4,5)]
    v = .1+p/(p+.05)
    raw = np.array([v[a]*v[b]/v[(f==f[a]) & (h==h[a])].sum()/(f==f[a]).sum() for a,b in zip(i,j)])
    np.testing.assert_allclose(w,raw*y.sum()/raw.sum())
    _,_,even = m.pairs(p,f,h,y,False)
    np.testing.assert_allclose(even[:4],np.repeat(even[0],4))
    np.testing.assert_allclose(even[-1]/even[0],16/6)


def test_pilot_only_standardization_and_shape():
    rng = np.random.default_rng(986)
    p = rng.random(70)
    raw = rng.random((70,2))
    seq = rng.dirichlet(np.ones(6),70)
    x = rng.normal(size=(70,30))
    x[:,1] = 8.
    a = m.features(p,raw,seq,x,55)
    assert a.shape==(70,32)
    assert abs(a).max()<=4
    x[-1,13] = -12.
    p[-1] = .999
    np.testing.assert_equal(m.features(p,raw,seq,x,55)[:-1],a[:-1])


def test_pair_and_row_objectives_match_scalar_loss_and_numerical_gradient():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(8,5))
    p = rng.uniform(.01,.5,8)
    f = np.repeat([3,5],4)
    h = np.repeat([24,26],4)
    y = np.array([1,0,0,1,1,0,1,1],bool)
    center = rng.normal(size=5)
    beta = rng.normal(size=5)
    for mode in ('joint','rows'):
        train = m.design(x,p,f,h,y,mode)
        def scalar(v):
            risk = expit(m.odds(p)+x@v)
            loss = 32*((v-center)**2).sum()
            if mode=='rows':
                return loss-sum(np.log(r if event else 1-r) for r,event in zip(risk,y))
            for i,j,w in zip(*m.pairs(p,f,h,y,True)):
                correct = risk[i]*(1-risk[j])
                wrong = risk[j]*(1-risk[i])
                loss -= w*np.log(correct/(correct+wrong))
            return loss
        score,grad = m.objective(beta,train,center)
        np.testing.assert_allclose(score,scalar(beta))
        np.testing.assert_allclose(grad,approx_fprime(beta,scalar,1.e-7),atol=5.e-6,rtol=1.e-6)
        fitted = m.fit(train,center)
        assert np.linalg.norm(m.objective(fitted,train,center)[1],ord=np.inf)<1.e-5


def test_conditional_probabilities_conserve_expected_counts_and_ignore_other_frames():
    a = np.array([.000002,.5,.9,.03,.15,.017])
    d = np.array([2.,-2.,1.,-.8,.2,1.3])
    f = np.array([0,0,0,1,1,1])
    h = np.array([48,48,48,48,48,50])
    pred = m.balance(a,d,f,h)
    np.testing.assert_allclose(np.add.reduceat(pred,[0,3,5]),np.add.reduceat(a,[0,3,5]),atol=1e-12)
    np.testing.assert_allclose(m.balance(a[:3],d[:3],f[:3],h[:3]),pred[:3])
    np.testing.assert_allclose(m.balance(a,np.zeros_like(d),f,h),a,atol=1e-13)
    np.testing.assert_allclose(m.balance(a,d+1,f,h),pred,atol=1e-12)


def test_two_stage_model_uses_only_pilot_responses():
    rng = np.random.default_rng(514)
    n = 75
    p = rng.uniform(.01,.5,n)
    f = np.repeat(np.arange(3),25)
    h = np.tile(np.repeat([24,26,48,50,52],5),3)
    order = np.argsort(h)
    y = np.tile([True,False,True,False,False],6)
    pilot = dict(p=p[order],x=rng.normal(size=(n,32)),f=f[order],h=h[order],y=y,a=p[order][30:])
    bank,info = m.learn([pilot])
    assert len(bank)==len(info['local'])==1
    assert bank[0].shape==(45,13)
    assert np.all((bank[0]>0)&(bank[0]<1))
    pilot['x'][30:]*=-.5
    other,note = m.learn([pilot])
    assert note==info
    assert not np.array_equal(other[0],bank[0])


def test_history_reselection_matches_independent_group_search():
    from scripts import systems_division_duel_score as s
    loss = np.random.default_rng(986).random((8,13))
    fields = dict(full=np.arange(13),singles=np.arange(5),history1=[1,4,11],
                  history2=[0,1,2,4,6,11],local=[0,2,8,11])
    reduced = s.minima(loss,fields)
    for k,j in fields.items():
        np.testing.assert_array_equal(reduced[k],loss[:,j].min(1))


def test_every_prior_group_and_new_pair_preserved():
    import json
    from pathlib import Path
    from scripts import systems_division_duel_score as s
    path = Path(__file__).resolve().parents[1]/'results/systems_division_trust_scores.json'
    scores = json.loads(path.read_text())
    names = list(scores['panels']['Clemson20']['all']['comparisons'])[:348]
    names += ['trust_cell',*m.NAMES[:-1]]
    labels,groups = s.roster(names)
    assert len(labels)==len(set(labels))==65341
    assert len(groups['history981'])==60727
    assert labels[groups['history981'][-1]]=='trust_cell'
    assert len(groups['local'])==26106
    assert not any('duel_joint' in k for k in labels)
    assert 'trust_cell+duel_local' in labels
