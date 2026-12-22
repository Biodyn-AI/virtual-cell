import numpy as np
from repeat_p27_predict import corrected, estimate, quadratic


def test_corrected_prior_uses_the_registered_two_residual_stages():
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(99)
    x=rng.random((64,3));q=rng.random((12,3))
    a=np.repeat([0,1],32);b=np.repeat([0,1],6)
    p=np.linspace(.15,.80,len(x));pq=np.linspace(.2,.8,len(q))
    y=p+.3*x[:,2]+.2*a*x[:,0]
    out=corrected(x,y,q,a,b,p,pq)
    fit=Ridge(4.).fit(quadratic(x),y-p)
    expected=pq+fit.predict(quadratic(q))
    for k in (0,1):
        chosen=a==k;mask=b==k
        local=Ridge(8.).fit(x[chosen]-.5,(y-p-fit.predict(quadratic(x)))[chosen])
        expected[mask]+=local.predict(q[mask]-.5)
    np.testing.assert_allclose(out['both'],expected)


def test_nominee_keeps_direct_half_fixed_when_changing_the_kinetic_prior():
    rng=np.random.default_rng(6)
    x=rng.random((64,3));y=rng.random(64);q=rng.random((20,3))
    groups=np.repeat(['well_a','well_b'],32);held=np.repeat(['well_a','well_b'],10)
    ages=np.linspace(0,1,80);profiles={}
    for s,curve in [('intact',ages**2),('disabled',1-ages),('empirical',np.sin(ages*6))]:
        profiles[s+'_p27']=curve;profiles[s+'_prb']=ages
    outputs=estimate(x,y,q,groups,held,profiles,np.array([8.,7.,4.]))
    assert len(set(outputs))>=65 and np.isfinite(np.array(list(outputs.values()))).all()
    for tag in ('intact','disabled','flat','empirical'):
        np.testing.assert_allclose(outputs[tag+'_blend'],.5*(outputs[tag+'_corrected']+outputs['extra_average']))
    assert np.abs(outputs['intact_blend']-outputs['disabled_blend']).max()>.01
