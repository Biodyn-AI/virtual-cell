import numpy as np
import pytest
from scipy.optimize import linprog
from scripts import systems_citrate_distribution as m
from scripts import systems_citrate_distribution_score as score


def test_transport_identity_orthogonal_and_reflection():
    rng = np.random.default_rng(923)
    source = np.sqrt(rng.dirichlet(np.ones(6),12))
    truth = np.sqrt(rng.dirichlet(np.ones(6),12))
    for a,b in zip(source,truth,strict=True):
        np.testing.assert_allclose(m.move(a[None],b[None],a)[0],b*b,atol=1.e-13)
    np.testing.assert_allclose(m.move(source,source,truth[0]),np.tile(truth[0]**2,(12,1)),atol=1.e-13)
    u,v,w = np.eye(6)[:3]
    np.testing.assert_allclose(m.move(u[None],v[None],w)[0],v,atol=1.e-13)
    np.testing.assert_allclose(m.move(u[None],v[None],v)[0],u,atol=1.e-13)


@pytest.mark.filterwarnings("ignore:Unrecognized options detected.*threads.*:scipy.optimize.OptimizeWarning")
def test_decision_is_linear_program_solution_with_ties():
    rng = np.random.default_rng(399)
    for n in (1,5,11):
        cloud = rng.dirichlet(np.ones(6),n)
        weights = rng.dirichlet(np.ones(n))
        # Variables are the six shares and six absolute errors per row.
        z = np.tile(np.eye(6),(n,1))
        identity = np.eye(n*6)
        # HiGHS shares a worker pool across calls. Match the single worker in the growth tests.
        answer = linprog(np.r_[np.zeros(6),np.repeat(weights,6)],
                         np.block([[z,-identity],[-z,-identity]]),np.r_[cloud.ravel(),-cloud.ravel()],
                         np.r_[np.ones(6),np.zeros(6*n)][None],[1.],method='highs',options={'threads':1})
        assert answer.success
        point = m.decision(cloud,weights)
        assert abs(weights@abs(point-cloud).sum(1)-answer.fun)<1.e-10
        assert point.min()>=0 and abs(point.sum()-1)<1.e-12
    np.testing.assert_allclose(m.decision(np.eye(6),np.ones(6)/6),np.ones(6)/6)
    np.testing.assert_allclose(m.decision(np.eye(6)[:2],[.7,.3]),np.eye(6)[0])


def test_delete_person_with_all_tumors_without_rescaling():
    rng = np.random.default_rng(57)
    x,y = rng.normal(size=(11,4)),rng.normal(size=(11,6))
    w = rng.dirichlet(np.ones(11))
    donors = np.arange(11)//3
    fit,removed = m.ridge(x,y,w,donors)
    for i in [None,*np.unique(donors)]:
        use = np.ones(11,bool) if i is None else donors!=i
        beta = np.linalg.solve((x[use].T*w[use])@x[use]+.04*np.eye(4),(x[use].T*w[use])@y[use])
        index = use if i is None else ~use
        np.testing.assert_allclose((fit if i is None else removed)[index],x[index]@beta,atol=1.e-13)


def test_fold_mask_measurement_mass_and_control_membership():
    rng = np.random.default_rng(844)
    d = np.arange(14)//2
    mass = rng.uniform(.03,.25,len(d))
    nested = mass[:,None,None]*rng.dirichlet(np.ones(6),(len(d),6))
    outer = nested.copy()
    y = mass[:,None]*rng.dirichlet(np.ones(6),len(d))
    visible = rng.uniform(size=(len(d),20))
    held = d==0
    nested[held] = np.nan
    with pytest.raises(ValueError):
        m.fit(held,d,nested,outer,y,visible)
    y[held] = np.nan
    pred,anchor,_ = m.fit(held,d,nested,outer,y,visible)
    assert pred.shape==(8,2,6) and pred.min()>=0
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    outer[~held] = np.nan
    np.testing.assert_equal(pred,m.fit(held,d,nested,outer,y,visible)[0])
    with pytest.raises(ValueError):
        m.fit(held,np.zeros_like(d),nested,outer,y,visible)
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert len(score.REFERENCES)==4 and score.REFERENCES[-1]=='reference911'
    assert all(m.NAMES[-1] not in labels[i].replace('distribution923/','') for i in group['eligible'])
    assert loss.shape==(7,len(labels)) and labels[-1]==m.NAMES[-1]
