import numpy as np
from scripts import systems_cd4_transport as model


def test_balancing_matches_explicit_iterative_scaling():
    rng = np.random.default_rng(42)
    k = np.exp(rng.normal(size=(27,13)))
    w0 = k.copy()
    for _ in range(500):
        w0 /= w0.sum(1,keepdims=True)
        w0 *= (27/13)/w0.sum(0,keepdims=True)
    w,gap = model.balance(k)
    assert gap<1.e-9
    np.testing.assert_allclose(w,w0,atol=2.e-10,rtol=0.)
    np.testing.assert_allclose(w.sum(1),1.,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(w.sum(0),27/13,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(model.balance(np.ones_like(k))[0],np.full_like(w,1/13))


def test_equal_supply_and_order_invariance():
    rng = np.random.default_rng(771)
    x,q = rng.poisson(.7,(128,6)),rng.poisson(1.3,(359,6))
    y = rng.poisson(1.5,len(x))
    a,summary = model.person(x,q,y)
    assert summary['gap']<1.e-9 and summary['max_imbalance']>0.
    ir,iq = rng.permutation(len(x)),rng.permutation(len(q))
    b,_ = model.person(x[ir],q[iq],y[ir])
    for key in ['balanced','local']:
        np.testing.assert_allclose(a[key][iq],b[key],atol=2.e-9,rtol=0.)
    assert np.max(abs(a['balanced']-a['rotated']))>.01
    for m in ['balanced','rotated']:
        table = a[m].reshape(len(q),4,-1)
        np.testing.assert_allclose(table[:,:,0].mean(0),.5,atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(table[:,:,2].mean(0),(y==0).mean(),atol=1.e-10,rtol=0.)


def test_all_cells_identical():
    x,y = np.zeros((128,6)),np.zeros(128)
    packet,_ = model.person(x,x,y)
    for m in packet:
        assert np.isfinite(packet[m]).all()
        np.testing.assert_allclose(packet[m],packet['balanced'],atol=1.e-12)
