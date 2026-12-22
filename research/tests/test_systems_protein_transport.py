"""No experimental inputs. Explicit small problems and rank arithmetic."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import kl_div

from scripts import systems_protein_transport as model


def test_solution_by_direct_objective():
    k=np.exp(np.random.default_rng(42).normal(size=(5,3)))
    mat,dust,diag=model.solve(k)
    targets=np.full(3,.3)
    prior=np.column_stack([k*targets,np.full(5,.1)])
    def loss(a):
        u=a.reshape(5,4)
        return kl_div(u,prior).sum()/5+2*kl_div(u[:,:3].mean(0),targets).sum()
    def grad(a):
        u=a.reshape(5,4)
        g=np.log(u/prior)
        g[:,:3]+=2*np.log(u[:,:3].mean(0)/targets)
        return g.ravel()/5
    sol=minimize(loss,np.full(20,.25),jac=grad,method='SLSQP',bounds=[(1e-10,1.)]*20,
                 constraints=[dict(type='eq',fun=lambda a:a.reshape(5,4).sum(1)-1)],
                 options={'ftol':1.e-14})
    proposed=np.column_stack([mat,dust])
    assert sol.success
    np.testing.assert_allclose(sol.x,proposed.ravel(),atol=5.e-7)
    assert abs(sol.fun-loss(proposed))<1.e-11 and diag['residual']<1.e-9


@pytest.mark.parametrize('bad',[np.array([[1.,0.]]),np.array([[np.inf]]),np.zeros((2,0))])
def test_bad_weights(bad):
    with pytest.raises(ValueError):
        model.solve(bad)


def test_limited_plans():
    rng=np.random.default_rng(12)
    k=np.exp(rng.uniform(-6,6,(50,128)))
    hard,dust,_=model.solve(k,0.,np.inf)
    np.testing.assert_allclose(hard.mean(0),1/128,atol=1.e-11)
    assert not dust.any()
    plain,dust,_=model.solve(k,.1,0.)
    np.testing.assert_allclose(plain/(1-dust[:,None]),k/k.sum(1,keepdims=True))
    soft,other,stats=model.solve(k)
    assert np.std(soft.mean(0))<np.std(plain.mean(0))
    assert np.all((other>0)&(other<1))
    assert stats['unmatched']==pytest.approx(other.mean())
    _,dust,_=model.solve(k*.01)
    assert dust.mean()>other.mean()


def fixture(seed=2,n=70):
    rng=np.random.default_rng(seed)
    y=rng.integers(0,20,(128,6))
    x=rng.integers(0,17,(128,5))
    query=rng.integers(0,12,(n,5))
    p=rng.dirichlet(np.ones(65),size=(n,6))
    return x,y,query,np.cumsum(p,axis=-1)[:,:,:-1]


def test_positions_agree_with_pairwise_comparisons():
    rng=np.random.default_rng(4)
    p=rng.dirichlet(np.ones(65),size=(36,6))
    lower=np.tril(np.ones((65,65)),-1)+.5*np.eye(65)
    exact=np.array([(a@lower@a.T).mean(1) for a in p.transpose(1,0,2)]).T
    ranks=(p*model.position(p)).sum(2)
    np.testing.assert_allclose(ranks,exact)
    np.testing.assert_allclose(ranks.mean(0),.5)


def test_six_markers_share_weights_except_marginal_control():
    x,y,q,cdf=fixture()
    y[:,2]=y[:,0]
    cdf[:,2]=cdf[:,0,::-1]*0.+.1
    direct,terms,stats=model.transform(x,y,q,cdf)
    assert terms.shape==(len(q),6,8,7)
    assert len(stats)==8
    for name in ['forced','hard']:
        i=model.VARIANTS.index(name)
        np.testing.assert_allclose(terms[:,0,i,0],terms[:,2,i,0],atol=2.e-10)
    j=model.VARIANTS.index('marginal')
    assert np.max(abs(terms[:,0,j,0]-terms[:,2,j,0]))>.001
    np.testing.assert_allclose(direct,model.project(terms[:,:,-1,0]+.5))
    np.testing.assert_allclose(terms.mean(0),0.,atol=2.e-14)


def test_equivariance_and_ties():
    x,y,q,cdf=fixture()
    q[0]=q[1]
    cdf[0]=cdf[1]
    direct,terms,_=model.transform(x,y,q,cdf)
    np.testing.assert_allclose(terms[0],terms[1],atol=1.e-13)
    p=np.random.default_rng(28).permutation(len(q))
    alt,other,_=model.transform(x[::-1],y[::-1],q[p],cdf[p])
    assert model.VARIANTS[-2]=='broken'
    np.testing.assert_allclose(direct[p],alt,atol=2.e-13)
    np.testing.assert_allclose(terms[p,:,:-2],other[:,:,:-2],atol=2.e-13)
    assert np.max(abs(terms[p,:,:,-1]-other[:,:,:,-1]))>1.e-6
    cdf[1,2,-1]=-8.
    with pytest.raises(ValueError):
        model.transform(x,y,q,cdf)


def test_marker_evidence_and_unmatched_fallback():
    x,y,q,cdf=fixture()
    mass=np.diff(cdf,axis=2,prepend=0.,append=1.)
    bins=np.searchsorted(model.rank.GRID,y)
    log=model.evidence(mass,bins)
    m,j=2,17
    pos=model.position(mass)[m]
    score=mass[:,m]@np.exp(-.5*((pos-pos[bins[j,m]])/.1)**2)
    np.testing.assert_allclose(log[m,:,j],np.log(.1+.9*score/score.mean()))
    back=model.posterior(mass,bins,np.zeros((len(q),128)),np.ones(len(q)))
    np.testing.assert_allclose(back,mass)
    whole=model.posterior(mass,bins,np.full((len(q),128),1/128),np.zeros(len(q)))
    for m in range(6):
        np.testing.assert_allclose(whole[0,m],np.bincount(bins[:,m],minlength=65)/128)


def test_cross_site_training():
    rng=np.random.default_rng(14)
    grams={key:model.rank.moments(rng.normal(size=(28,6,280)),rng.random((28,6))) for key in 'ABC'}
    weights,error=model.fit(grams,'B')
    assert weights.shape==(9,6,280) and error<1.e-10
    grams['B'][:]=np.nan
    np.testing.assert_array_equal(weights,model.fit(grams,'B')[0])
    for i in range(8):
        other=np.ones(56,bool)
        other[7*i:7*(i+1)]=False
        assert not weights[i+1,:,224:][:,other].any()
    assert not weights[0,:,224:].any()
    assert model.METHODS[-1]=='transport_joint'


def name_list(run):
    names=[*run.prior.PUBLIC,*run.prior.CONVENTIONAL]
    return [*names,*[f'x{i}' for i in range(len(names),353)],'support',*model.rank.METHODS,*model.METHODS]


def test_fields_include_all_historical_mixtures():
    from scripts import systems_protein_transport_run as run
    labels=name_list(run)
    names,spec=model.rank.field(labels)
    groups=run.groups(labels,names,spec)
    count=lambda n:n+3*n*(n-1)//2
    assert len(labels)==371 and len(names)==count(371)
    assert len(groups['full'])==len(names)-1
    assert len(groups['eligible'])==count(370)
    assert len(groups['prior831'])==count(362)
    assert len(groups['old'])==count(354)
    assert len(groups['original506'])==count(353)+1
    assert len(groups['combined'])==590
    assert len(groups['singles'])==370 and 370 not in groups['singles']
    assert len(set(names))==len(names)
    old=model.rank.field(labels[:362])[0]
    assert [names[i] for i in groups['prior831']]==old
    for name in ('support',*model.rank.METHODS,*model.METHODS[:-1]):
        np.testing.assert_array_equal(groups[name],[labels.index(name)])


def test_verdict_and_repetition():
    from scripts import systems_protein_transport_run as run
    def compare(x,keys,draws=16384,protocol=None):
        assert protocol==845 and keys[-1]==model.METHODS[-1]
        return dict(gain=1.,interval97_5=[.1,.2],leave_one_gain=[.15,.18],draws=draws)
    names=['dummy',model.METHODS[-1]]
    fields={key:np.array([0]) for key in ('full',*run.CONTROLS,'other')}
    def positive():
        return run.assess(np.ones((3,2)),names,fields,compare,list(fields))
    sites=dict(A=positive(),B=positive())
    assert all(len(sites['A'][k])==2 for k in ('full',*run.CONTROLS))
    assert len(sites['A']['other'])==1 and run.verdict(sites)['attribution']
    sites['A']['transport_forced']['16384']['leave_one_gain']=[-.2,.4]
    assert run.verdict(sites)['historical'] and not run.verdict(sites)['attribution']
    sites['B']['full']['65536']['interval97_5']=[-.5,-.001]
    assert not run.verdict(sites)['historical']
    assert run.verdict(sites)['losses']==['B']


def test_joint_calibration_design_drops_rotated_831_control():
    from scripts import systems_protein_transport_run as run
    rng=np.random.default_rng(133)
    old=rng.normal(size=(7,6,199))
    extended=rng.normal(size=(7,6,25))
    additional=rng.normal(size=(7,6,8,7))
    full=run.design(old,extended,additional)
    assert full.shape==(7,6,280)
    np.testing.assert_array_equal(full[:,:,199:224],extended)
    np.testing.assert_array_equal(full[:,:,273:],additional[:,:,7])
    with pytest.raises(ValueError):
        run.design(old,extended,additional[:-1])
