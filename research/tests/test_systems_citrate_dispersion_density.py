"""Specified density, coverage and paired-reselection checks for study 1027."""
import numpy as np
from scipy.stats import t
from scripts import systems_citrate_dispersion_density as m


def test_equal_laws_center_and_tails():
    d=np.array([0,1,1,2])
    center=np.full((4,5,6),1./6.)
    width=np.full_like(center,.2)
    truth=center[:,0].copy()
    weights=np.full((3,5,6),.2)
    raw=m.metrics(d,truth,center,width,weights)
    assert raw['log_density'].shape==(4,7,6)
    for i,df in enumerate([7,6,6,7]):
        np.testing.assert_allclose(raw['log_density'][i],t.logpdf(0,df)-np.log(.2))
        np.testing.assert_allclose(raw['outside'][i],t.cdf(-1./1.2,df)+t.sf(5./1.2,df))
    for k in ('coverage50','coverage80','coverage95'):
        assert np.all(raw[k]==1.)


def test_log_mixture_uses_densities_and_person_specific_weights():
    d=np.array([1,4,1,3])
    center=np.full((4,5,6),1./6.)
    width=np.broadcast_to(np.linspace(.1,.5,5)[None,:,None],center.shape)
    weights=np.zeros((3,5,6))
    weights[0,2]=weights[1,3]=weights[2,0]=1.
    raw=m.metrics(d,center[:,0],center,width,weights)['log_density']
    np.testing.assert_allclose(raw[np.arange(4),[2,0,2,3]],raw[:,-1])
    np.testing.assert_allclose(raw[:,-2],np.log(np.exp(raw[:,:5]).mean(1)))


def test_winner_is_reselected_and_tumors_balanced_within_person():
    d=np.array([0,1,1,2])
    logp=np.zeros((4,7,6))
    logp[0,0]=.6
    logp[1,1]=1.
    logp[:,-1]=.9
    check=m.aggregate(d,{'log_density':logp})
    assert check['best']=='constant'
    np.testing.assert_allclose(check['gains']['best']['point'],.7)
    np.testing.assert_allclose(check['gains']['best']['omissions'],[.65,.6,.6])
