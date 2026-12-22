"""Historical citrate contrast and constrained allocation checks."""
import numpy as np
import pytest
from scipy.optimize import minimize

from scripts.repeat_citrate_deviations import deviations, allocate, forecast, floor


def rows():
    rng=np.random.default_rng(814)
    m=rng.uniform(.01,.5,10)
    d=np.repeat(np.arange(4),[2,3,2,3])
    x=m[:,None,None]*rng.dirichlet(np.ones(6),size=(len(d),6))
    y=m[:,None]*rng.dirichlet(np.ones(6),size=len(d))
    return x,y,d,m


def test_remove_measured_mass_and_group_shift():
    x,y,d,m=rows()
    v=deviations(x,m,d)
    np.testing.assert_allclose(v.sum(2),0.,atol=1.e-14)
    for k in np.unique(d):
        np.testing.assert_allclose(v[d==k].sum(0),0.,atol=1.e-14)
    np.testing.assert_allclose(deviations(y+m[:,None]*.7,m,d),deviations(y,m,d),atol=1.e-14)


@pytest.mark.parametrize('n',[2,4,8])
def test_projection_agrees_with_independent_solver(n):
    rng=np.random.default_rng(n)
    base=rng.uniform(.01,.1,(n,6))
    base[:,0]=0.
    m=base.sum(1)
    cols=base.sum(0)
    z=rng.normal(size=base.shape)*.1
    fitted,check=allocate(z,m,cols)
    assert fitted.min()>=0 and check<1.e-11
    np.testing.assert_allclose(fitted.sum(0),cols,atol=1.e-11)
    np.testing.assert_allclose(fitted.sum(1),m,atol=1.e-11)
    def equality(v):
        a=v.reshape(n,5)
        return np.r_[a.sum(1)-m,a.sum(0)[:-1]-cols[1:-1]]
    optimal=minimize(lambda v: .5*np.square(v-z[:,1:].ravel()).sum(),base[:,1:].ravel(),
                     jac=lambda v:v-z[:,1:].ravel(),method='SLSQP',bounds=[(0.,None)]*(5*n),
                     constraints={'type':'eq','fun':equality},options={'ftol':1.e-13})
    assert optimal.success
    np.testing.assert_allclose(fitted[:,1:].ravel(),optimal.x,atol=2.e-8)


def test_tumor_forecasts_conserve_row_and_channel_totals():
    from scripts.repeat_citrate_redistribution import forecast as previous, NAMES
    x,y,d,m=rows()
    select=d==1
    held=x[select]
    p,stats=forecast(d[~select],x[~select],y[~select],held)
    prior,_=previous(x[~select],m[~select],d[~select],y[~select],held,m[select])
    start=prior[NAMES.index('redistribute/diagonal')]
    assert p.shape==(8,3,6) and p.min()>=0. and stats['replay']<1.e-7
    np.testing.assert_allclose(p.sum(2),np.tile(m[select],(8,1)),atol=1.e-11)
    for j in (0,1,3,4,5,6,7):
        np.testing.assert_allclose(p[j].sum(0),start.sum(0),atol=1.e-11)
    pair=np.einsum('e,nek->nk',stats['anchor'],held)
    np.testing.assert_allclose(p[2].sum(0),pair.sum(0),atol=1.e-11)
    repeat,_=forecast(d[~select],x[~select],y[~select],held[::-1])
    np.testing.assert_allclose(p,repeat[:,::-1],atol=1.e-11)


def test_one_tumor_has_no_freedom():
    x,y,d,m=rows()
    p,stats=forecast(d[2:],x[2:],y[2:],x[:1])
    np.testing.assert_allclose(p[0],p[-1],atol=1.e-11)
    np.testing.assert_allclose(p[-1],stats['baseline'],atol=1.e-11)


def test_fixed_totals_error_floor_attainable():
    x,y,d,m=rows()
    for k in np.unique(d):
        truth=y[d==k]
        pred=x[d==k,0]
        np.testing.assert_allclose(floor(truth,pred),.5*abs((truth-pred).sum(0)).sum()/len(pred))
        assert floor(truth,truth)==0.
        assert floor(truth,pred)<=.5*abs(truth-pred).sum()/len(pred)+1.e-11
    with pytest.raises(ValueError):
        floor(y,x[:,0]*1.3)


def test_missing_training_measurement_rejected():
    x,y,d,m=rows()
    y[2]=np.nan
    with pytest.raises(ValueError):
        forecast(d[2:],x[2:],y[2:],x[:2])
