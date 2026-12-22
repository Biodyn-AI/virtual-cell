from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_mixing_populations_is_linear_in_abundance():
    from reentry_context import stock_mixture
    folds=np.array([2.,-1.])
    r=stock_mixture(folds,np.array([0.,.5,1.]))
    np.testing.assert_allclose(r[:,0],0)
    np.testing.assert_allclose(r[:,-1],folds)
    np.testing.assert_allclose(r[:,1],np.log2([2.5,.75]))


def test_readout_fits_only_the_giotti_prefix():
    from reentry_context import anchor_projection
    t=np.array([0.,6.,12.,18.,24.])
    y=np.array([[0.,.2,.7,1.,1.2]])
    f=np.array([[0.,.1,.3,.8,.9]])
    before=anchor_projection(t,y,f)
    y[:,3:]=99
    for k,v in before.items():
        np.testing.assert_equal(v,anchor_projection(t,y,f)[k])
