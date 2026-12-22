"""Verify the common setpoint issuer without any destination data."""
import numpy as np
from scripts.systems_setpoint_issue import curves
from vhcell.systems_setpoint import MODES, design
from vhcell.systems_elongation import observe, covariance, measurements, condition
from scipy import sparse


def test_nested_and_plateau_recompute_initiation_without_rna():
    clock=np.array([0.,20.,40.,60.,120.,240.,480.])
    op=observe(clock,np.full((3,2,5),2000.),2000.)
    kernel=covariance(clock)
    x=design((sparse.eye(3),)*3,'setpoint')
    base=np.full((3,len(clock)),.02)
    base[:,0]=0.
    def raw(names,times):
        change=np.zeros((len(names),3,len(set(times))-1))
        change[:,1,:]=1.
        return dict(genes=['A','B','C'],names=names,minutes=np.array(times),
                    counts=np.full((len(names),3,len(times)),100),log2fc=change)
    pol=raw(['promoter','early_body','distal'],[0,0,20,20,60,60])
    ac=raw(['acetyl'],[0,0,20,40,60,120,240])
    y,r,_=measurements(pol,ac,'elongation')
    parent=condition(base,kernel,op,y,r,'elongation')[0]
    for mode in MODES:
        stock,fit=curves(clock,base,kernel,op,x,pol,ac,mode)
        assert np.isfinite(stock).all() and not stock[:,0].any()
        assert fit['residual'].max()<1.e-7
        if mode=='no_durable':
            np.testing.assert_allclose(stock,parent,atol=2.e-12)
        elif mode=='plateau':
            np.testing.assert_allclose(stock[:,:-1],parent[:,:-1],atol=2.e-12)
            np.testing.assert_allclose(stock[:,-1],parent[:,-2],atol=2.e-12)
        elif mode=='no_external':
            np.testing.assert_allclose(stock,base,atol=2.e-12)
