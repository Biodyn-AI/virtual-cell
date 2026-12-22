"""Small independent examples for the two-program covariance estimators."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_normal
from vhcell import systems_covariance as cov


def test_equal_weights_identity_kernel_and_psd_boundary():
    for target in [np.array([[2.,.4],[.4,1.]]),np.array([[.2,-1.],[-1.,.2]])]:
        s,v = np.linalg.eigh(target)
        ref = (v*np.maximum(0.,s))@v.T/1.04
        actual = cov.surface(np.eye(2),np.arange(2),target,np.ones((2,2)))
        np.testing.assert_allclose(actual,ref,atol=1.e-9,rtol=0.)
        flat = cov.surface(np.eye(2),np.arange(2),target,np.ones((2,2)),fixed=True)
        np.testing.assert_allclose(flat,np.eye(2)*np.trace(target)/2.08)
        np.testing.assert_equal(cov.surface(np.eye(2),np.arange(2),target,np.zeros((2,2))),0.)


def test_weighted_fit_by_literal_design_matrix():
    b = np.array([[1.,.2],[.2,.7]])
    true = np.array([[1.,.25],[.25,.67]])
    slots = [0,1,1]
    y = b[slots]@true@b[slots].T
    weights = np.array([[1.,2.,3.],[2.,4.,5.],[3.,5.,6.]])
    x = np.array([np.outer(row,col).ravel() for row in b[slots] for col in b[slots]])
    w = weights.ravel()/weights.sum()
    coeff = np.linalg.solve((x.T*w)@x+.01*np.eye(4),(x.T*w)@y.ravel()).reshape(2,2)
    assert np.linalg.eigvalsh(coeff).min()>0.
    np.testing.assert_allclose(cov.surface(b,slots,y,weights),b@coeff@b.T,rtol=0.,atol=2.e-8)


def test_cross_moment_uses_reliability_corrected_products_and_clipping():
    y = np.array([[0.,2.,4.],[1.,2.,np.nan],[100.,4.,2.],[1.,4.,4.]])
    errors = np.tile(.02*np.eye(3),(4,1,1))
    errors[:,0,1]=errors[:,1,0]=.01
    errors[0,0,0]=.06
    assays=np.array([0,0,1])
    observed,w = cov.moments(y,errors,assays,raw=True)
    robust,_ = cov.moments(y,errors,assays)
    assert abs(robust[0,1])<abs(observed[0,1])/2
    for i in range(3):
        for j in range(3):
            use=np.isfinite(y[:,i]+y[:,j])
            weight = np.array([.15**4/((.15**2+e[i,i])*(.15**2+e[j,j])) for e in errors[use]])
            target = np.average(y[use,i]*y[use,j]-errors[use,i,j],weights=weight)
            np.testing.assert_allclose(observed[i,j],target)
            np.testing.assert_allclose(w[i,j],weight.sum()/[2,2,1][i]/[2,2,1][j])


def test_cross_program_pairing_eliminates_nonreplicating_signal():
    x = np.array([1.,-1.,1.,-1.])*.2
    y = np.array([1.,1.,-1.,-1.])*.2
    def common(right):
        block=np.column_stack([x,x,right])
        error=np.tile(.001*np.eye(3),(4,1,1))
        return cov.learn(np.eye(1),[0,0,0],block,error,np.arange(3),np.array([0,0,1]),'transfer')[0]
    assert common(x)[0,0]>.03
    assert common(-x)[0,0]<1.e-10
    assert common(y)[0,0]<1.e-10


def test_literal_gaussian_conditioning_with_array_pair_and_auxiliary():
    rng=np.random.default_rng(16)
    factors = rng.normal(size=(3,4,4))
    shared,d1,d2 = factors@factors.transpose(0,2,1)
    profiles = (shared,d1,d2)
    times=np.array([0,1,1,3,2])
    query=np.array([0,2,3])
    lab=np.array([0,0,0,1,2])
    y=rng.normal(size=(7,5))
    y[0]=np.nan
    y[1,1]=np.nan
    y[2,1:]=np.nan
    errors=np.tile(.1*np.eye(5),(7,1,1))
    errors[:,0,1]=errors[:,1,0]=.05
    scale=(1.,.5,4.)
    scores,mu,var = cov.conditional(y,errors,times,query,lab,profiles,scale)
    for i,row in enumerate(y):
        keep=np.isfinite(row)
        t=times[keep]
        sigma = shared[np.ix_(t,t)]+errors[i][np.ix_(keep,keep)]
        for label,contribution in enumerate((.25*d1,16*d2,.5*(d1+d2))):
            a=lab[keep]==label
            sigma+=np.outer(a,a)*contribution[np.ix_(t,t)]
        link=shared[np.ix_(query,t)]
        residual=shared[np.ix_(query,query)]-link@np.linalg.inv(sigma)@link.T
        score=multivariate_normal.logpdf(row[keep],cov=sigma) if keep.any() else 0.
        np.testing.assert_allclose(scores[i],score,atol=1e-10)
        np.testing.assert_allclose(mu[i],link@np.linalg.solve(sigma,row[keep]),atol=1e-10)
        np.testing.assert_allclose(var[i],np.diag(residual),atol=1e-10)


def test_continuous_median_and_zero_signal():
    means = np.array([[[0.,1.],[1.,-1.],[4.,0.]],[[0.,0.],[0.,0.],[0.,0.]]])
    var = np.array([[[.01,1.],[.04,2.],[5.,.04]]]*2)
    p = np.array([[.3,.3,.4],[.5,.1,.4]])
    actual=cov.continuous(means,var,p)
    cdf=(ndtr((actual[:,None]-means)/np.sqrt(var))*p[:,:,None]).sum(1)
    np.testing.assert_allclose(cdf,.5,atol=2.e-10,rtol=0.)
    np.testing.assert_array_equal(actual[1],0.)


def test_synthetic_forecast_masks_orientation_and_fit_gene_exclusion():
    n=48
    genes=np.array([str(i) for i in range(n)])
    rng=np.random.default_rng(110)
    times=np.array([30,90,180])
    y=rng.normal(size=(n,len(times)))*.25
    sources={k:(genes,times,y+rng.normal(size=y.shape)*.03) for k in ('GSE69822','E-MTAB-9881')}
    anchor=rng.normal(size=n)
    gains={k:rng.uniform(.8,1.2,size=n) for k in sources}
    history=np.array([[0.,0.,0.],[30.,1.,1.],[300.,.2,.3]])
    i,j = np.random.default_rng(635).permutation(n)[::2][:2]
    for g,t,v in sources.values():
        v[i]=np.nan
    def run():
        return cov.forecast(sources,gains,anchor,times,history,np.full(n,10.),np.full(n,230.),None)
    forecasts=run()
    assert tuple(forecasts)==cov.NAMES and len(forecasts)==14
    for key,v in forecasts.items():
        assert v.shape==(n,3) and np.isfinite(v).all()
        if key!='cov_anchor':
            np.testing.assert_allclose(v[i],0.,atol=1.e-12)
    target=np.random.default_rng(635).permutation(n)[::2][2]
    sources['GSE69822'][2][j]=80.
    anchor[j]=-80.
    updated=run()
    for key,v in forecasts.items():
        np.testing.assert_allclose(v[target],updated[key][target],atol=1.e-10,rtol=0.)
