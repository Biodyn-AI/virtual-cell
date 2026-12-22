import numpy as np
from scripts import growth1071_issue as fit


def test_products_order_and_axis_symmetry():
    x = np.arange(48,dtype=float).reshape(3,16)
    swapped = x.copy()
    swapped[:,:9] = x[:,[3,4,5,0,1,2,7,8,6]]
    for i in [1,4]:
        x[:,i] = swapped[:,i] = 0.
    z = fit.canonical(x)
    np.testing.assert_array_equal(z,fit.canonical(swapped))
    phi = fit.expand(z)
    assert phi.shape==(3,153)
    np.testing.assert_array_equal(phi[:,17:33],z[:,0:1]*z)


def test_robust_fit_with_repeated_inputs_and_dominant_labels():
    z = np.zeros((400,16))
    phi = fit.expand(z)
    labels = np.r_[np.ones(380),np.ones(20)*100.]
    b = fit.solve(phi,labels,np.ones(len(labels)))
    assert 1.<b[0]<1.4
    np.testing.assert_array_equal(b[1:],0.)


def test_no_support_has_no_timed_component_and_fixed_weights_ignore_counts():
    rng = np.random.default_rng(59)
    a,c,n,x = [rng.random((19,k)) for k in (3,3,11,2)]
    counts = np.zeros((19,5))
    p,w = fit.compose(a,c,n,counts,x)
    np.testing.assert_array_equal(w,0.)
    np.testing.assert_allclose(p[:,-1],a[:,0]+c[:,1]+(n[:,5]+n[:,6])/2+x[:,0]/4)
    other,_ = fit.compose(a,c,n,counts+999.,x)
    np.testing.assert_array_equal(p[:,1],other[:,1])
    np.testing.assert_allclose(p[:,-1]-p[:,0],x[:,0]/4)
