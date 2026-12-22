"""Small independent examples for the study 1005 forecast and release gates."""
from itertools import product
import numpy as np
from scripts import systems_protein_distillation as m
from scripts import systems_protein_distillation_score as score


def test_teacher_losses_match_explicit_predictions():
    rng = np.random.default_rng(128)
    errors = rng.normal(size=(4,9,10))
    candidates = np.eye(10)
    mixtures = [.25*j*a+(1-.25*j)*b for i,a in enumerate(candidates)
                for b in candidates[i+1:] for j in (1,2,3)]
    choices = np.vstack((candidates,mixtures))
    losses = ((errors@choices.T)**2).sum(axis=1)
    env = np.array([p for p in product(range(9),repeat=4) if sum(p)==8])
    order = np.argsort(env@(losses/losses.min(1,keepdims=True)),kind='stable')
    winners = m.winners(errors.transpose(0,2,1)@errors)
    np.testing.assert_array_equal(winners,choices[order[:,:16].ravel()])
    assert winners.shape==(2640,10)


def test_basis_recovers_second_moment():
    rng = np.random.default_rng(31)
    bank = rng.random((140,11))
    center = rng.random(11)
    b = m.basis(bank,center,5)
    np.testing.assert_allclose(b.T@b,(bank-center).T@(bank-center)/140,atol=.2)
    assert b.shape==(5,11)
    np.testing.assert_allclose(m.basis(bank,center,11).T@m.basis(bank,center,11),
                               (bank-center).T@(bank-center)/140,atol=2e-14)


def test_visible_rows_cannot_see_other_markers_and_tied_residuals_center():
    rng = np.random.default_rng(25)
    x,q = rng.poisson(1,(128,5)),rng.poisson(2,(200,5))
    r,u = m.design(x,q)
    assert u.shape==(200,25)
    np.testing.assert_allclose(r.reshape(4,32,-1).mean(1),0.,atol=1.e-14)
    np.testing.assert_allclose(u.mean(0),0.,atol=1.e-14)
    p = np.full((128,6),.5)
    np.testing.assert_array_equal(m.residual(np.ones_like(p),p),0.)
    y = np.arange(128)[:,None]*np.ones((128,6))
    np.testing.assert_allclose(m.residual(y,p)[:,0],np.tile(np.arange(32)/31-.5,4),atol=1e-14)


def test_personal_and_cohort_normal_equations_jointly():
    rng = np.random.default_rng(61)
    h,d = rng.normal(size=(4,6,25,16)),rng.normal(size=(4,6,25))
    j = h.transpose(0,1,3,2)
    w = m.solve(j@h,(j@d[...,None])[...,0],1.,4.)
    a = w.sum(0)/(4+1/4)
    b = w-a
    residual = ((j@h)@w[...,None]-j@d[...,None])[...,0]
    np.testing.assert_allclose(residual.sum(0)+a,0.,atol=1.e-11)
    np.testing.assert_allclose(residual+4*b,0.,atol=1.e-11)
    np.testing.assert_allclose(m.solve(j@h,0*b,1.,4.),0.)

def test_field_and_no_qualification_on_a_single_site():
    methods = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(333-len(methods))]
    labels,_,groups = score.fields(methods+m.NAMES)
    assert len(labels)==176302 and labels[333]=='distillation1005'
    assert len(groups['previous'])==166167 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*342
    assert len(groups['full'])==len(labels)-1
    assert all(333 not in g for g in groups.values())
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in m.REQUIRED} for site in m.prior.SITES}
    for index in (0,1):
        site = m.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in m.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[m.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']


def test_ten_integrated_predictions_and_no_change_if_agreement():
    rng = np.random.default_rng(128)
    x,q = rng.poisson(1,(128,5)),rng.poisson(2,(200,5))
    r,u = m.design(x,q)
    e = rng.normal(size=(128,6))
    bank = np.full((310,200,6),.5)
    directions = rng.normal(size=(3,16,310))
    row = m.moments(bank,np.eye(310)[0],directions,r,u,e)
    pred = np.stack(list(m.predict([row,row])))
    assert pred.shape==(10,2,200,6)
    np.testing.assert_allclose(pred,.5,atol=2e-12)
