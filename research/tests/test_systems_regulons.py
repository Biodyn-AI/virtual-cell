"""Small direct checks for the out-of-gene regulon prior."""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.stats import multivariate_normal

from vhcell import systems_regulons as model


def test_graph_sign_and_degree_permutation():
    genes = [str(i) for i in range(60)]
    evidence = SimpleNamespace(transcription={(f'f{i%3}',g):(-1.)**i for i,g in enumerate(genes)},
                               signaling={('u','f0'):-1.,('u','f1'):1.})
    split = model.groups(len(genes))
    network = model.networks(evidence,genes,split)
    assert network['full'][0,-1]<0 and network['unsigned'][0,-1]>0
    assert network['direct'][1,1]==-1
    assert (network['full']!=network['shuffled']).nnz>0
    for fold in range(3):
        rows = split==fold
        np.testing.assert_allclose(network['full'][rows].sum(axis=0),
                                      network['shuffled'][rows].sum(axis=0),atol=1.e-14,rtol=0.)


def test_activity_against_three_dense_robust_solves():
    rng = np.random.default_rng(16)
    n,m = 34,4
    design = rng.normal(size=(n,4))
    t = np.array([10.,30.,90.,120.])
    h = model.temporal(np.linspace(5,280,n),t)
    y = rng.normal(size=(n,m))
    y[0,2] = np.nan
    variance = rng.uniform(.002,.04,(n,m))
    assay = np.array([0,0,0,1])
    fit = np.arange(n)%2==1
    matrix = np.array([np.outer(design[i],h[i,j]).ravel()
                       for i in range(n) for j in range(m)])
    s2 = .15**2+variance
    initial = .15**2/s2*5/(2*np.array([3,3,3,1]))*fit[:,None]*np.isfinite(y)
    weight = initial
    penalty = np.full(design.shape[1],2.)
    for iteration in range(3):
        gram = matrix.T @ (matrix*weight.ravel()[:,None])+np.diag(np.repeat(penalty,3))
        beta = np.linalg.solve(gram,matrix.T@(weight*np.nan_to_num(y)).ravel())
        fitted = (matrix@beta).reshape(n,m)
        if iteration==0:
            first = fitted.copy()
        residual = abs(np.nan_to_num(y)-fitted)
        weight = initial*np.minimum(1.,1.5*np.sqrt(s2)/np.maximum(residual,1.e-12))
        penalty = np.maximum(.35,2/(1.+(beta.reshape(-1,3)**2).sum(1)/.2**2)**.5)
    early,final = model.activity(sparse.csr_matrix(design),h,y,variance,assay,fit)
    np.testing.assert_allclose(first,early,atol=2e-7,rtol=0.)
    np.testing.assert_allclose(fitted,final,atol=2e-7,rtol=0.)
    y[~fit] = 50.
    np.testing.assert_array_equal(final,model.activity(sparse.csr_matrix(design),h,y,variance,assay,fit)[1])


def test_conditional_smoother_and_prior_mean_by_literal_gaussian_conditioning():
    rng = np.random.default_rng(32)
    n,m=14,3
    y = rng.normal(size=(n,m))*.22
    y[0] = np.nan
    y[1,2] = np.nan
    y[4,0] = np.nan
    fit = np.arange(n)%2==0
    correlation = np.tile(.3+.7*np.eye(m),(n,1,1))
    noise = np.tile(.01+.05*np.eye(m),(n,1,1))
    arms = np.array([0,0,1])
    smoother = model.condition(y,noise,arms,correlation,fit)
    log = []
    operators = []
    for i,vector in enumerate(y):
        keep = np.isfinite(vector)
        row = []
        response = []
        for scale,r in [(0.,0.)]+[(s,r) for s in [.08,.25,.75,2.] for r in [0.,.5,.95]]:
            common = scale**2*r*correlation[i]
            full = common + (1.-r)*scale**2*correlation[i]*np.equal.outer(arms,arms)+noise[i]
            restricted = full[np.ix_(keep,keep)]
            row.append(multivariate_normal.logpdf(vector[keep],cov=restricted) if keep.any() else 0.)
            matrix = np.zeros((m,m))
            matrix[:,keep] = common[:,keep]@np.linalg.inv(restricted)
            response.append(matrix)
        log.append(row)
        operators.append(response)
    density = np.exp(log)
    weight = np.ones(13)/13
    for _ in range(40):
        posterior = density[fit & np.isfinite(y).any(axis=1)]*weight
        weight = 1.+(posterior/posterior.sum(axis=1,keepdims=True)).sum(axis=0)
        weight /= weight.sum()
    posterior = density*weight
    p = posterior/posterior.sum(axis=1,keepdims=True)
    reference = np.einsum('nk,nkij->nij',p,np.array(operators))
    np.testing.assert_allclose(smoother,reference,atol=5.e-13)
    z = rng.normal(size=y.shape)
    updated = (smoother@np.nan_to_num(y)[:,:,None])[:,:,0] + model.innovation(smoother,z)
    correct = z+(reference@(np.nan_to_num(y)-z)[:,:,None])[:,:,0]
    np.testing.assert_allclose(updated,correct,atol=5.e-13)


def test_calibration_quadratic_normal_equations_and_robust_solution():
    rng = np.random.default_rng(64)
    x = rng.normal(size=(40,4))
    y = x@np.array([.3,-.4,.8,.2])
    expected = np.linalg.solve(x.T@x+.0005*len(y)*np.eye(4),x.T@y)
    np.testing.assert_allclose(model.coefficients(x,y,True),expected,atol=1.e-6)
    y[-1] += 100
    robust = model.coefficients(x,y)
    assert np.linalg.norm(robust-expected)<.025
    assert np.all(abs(model.coefficients(x,100*y))<=2.)


def test_degenerate_regression_and_full_source_isolation():
    n = 75
    rng = np.random.default_rng(33)
    names = [str(i) for i in range(n)]
    evidence = SimpleNamespace(transcription={(f'f{i%5}',g):(-1.)**i for i,g in enumerate(names)},
                               signaling={('u','f0'):-1.,('u','f1'):1.})
    query = np.array([30,90,180])
    assay = lambda: (query,rng.normal(size=(n,3))*.22,np.ones(n),None)
    programs = [[assay()],[assay(),assay()]]
    half = np.linspace(20,300,n)
    anchor = rng.normal(size=n)
    anchor[0] = np.nan
    programs[0][0][1][0] = np.nan
    original = model.predict(programs,names,query,half,anchor,evidence)
    assert tuple(original)==model.NAMES and len(original)==14
    assert all(v.shape==(n,3) and np.isfinite(v).all() for v in original.values())
    first,second = np.flatnonzero(model.groups(n)==0)[:2]
    programs[1][0][1][second] = 123.
    changed = model.predict(programs,names,query,half,anchor,evidence)
    for k in original:
        np.testing.assert_allclose(original[k][first],changed[k][first],atol=1.e-11,rtol=0.)
    zero = model.coefficients(np.zeros((10,5)),np.ones(10))
    np.testing.assert_array_equal(zero,np.zeros(5))
