import numpy as np
from scipy import sparse
import pytest

from vhcell.systems_site_kinetics import (Circuit, integrate, occupancy, BANK, outputs)


def fixture():
    # The first enzyme writes, the second removes and each is driven independently.
    graph = dict(nodes=np.array(['source','remover','substrate','other']),
                 substrate_node=np.array([2,2,3]),site_activity=np.array([1,-1,0]),
                 site_conflict=np.zeros(3,bool),site=np.array([0,0,1,2]),
                 enzyme_node=np.array([0,1,0,2]),operation=np.array([1,-1,1,1]),
                 self_edge=np.zeros(4,bool))
    allowed = np.ones(4,bool)
    classes = dict(kinase_compatible=allowed,compatible=allowed,strict=allowed)
    signal = sparse.csr_matrix(([1.,-1.,1.],([2,2,3],[0,3,2])),shape=(4,4))
    return graph,classes,signal,np.array([0,1])


def test_constant_balance_and_asymptotic_fraction():
    p0 = .1
    w = np.array([3.,1.,.25])
    e = np.array([1.,1.,2.])
    expect = p0*w/(p0*w+(1-p0)*e)
    after = occupancy(np.zeros(3),w,e,p0,2.,1000.)+p0
    np.testing.assert_allclose(after,expect)
    steady = np.array([.2,-.08,.1])
    np.testing.assert_array_equal(occupancy(steady,w,e,p0,2.,0.),steady)


def test_orientation_is_not_the_operation():
    model = Circuit(*fixture(),'balance')
    a = np.array([1.,0.,0.,0.])
    w,e = model.operations(a,a*0)
    np.testing.assert_allclose(w,[1.5,1.5,1.])
    np.testing.assert_array_equal(e,1.)
    a = np.array([0.,1.,0.,0.])
    w,e = model.operations(a,a*0)
    np.testing.assert_allclose(e,[1.5,1.,1.])
    np.testing.assert_array_equal(w,1.)
    np.testing.assert_allclose(model.feedback@np.array([.1,.1,.4]),0.)


def test_prevent_duplicate_causal_routes_in_nonclamped_nodes():
    balance = Circuit(*fixture(),'balance')
    duplicate = Circuit(*fixture(),'duplicate')
    old = Circuit(*fixture(),'no_feedback')
    assert balance.signal[2,0]==0 and balance.signal[2,3]==-.5
    assert duplicate.signal[2,0]==.25
    assert old.signal[2,0]==.5
    assert balance.signal[3,2]==1
    assert old.feedback.nnz==0
    assert balance.feedback[2,0]==.5 and balance.feedback[2,1]==-.5


def test_unresolved_classes_and_unknown_node_do_not_invent_effects():
    graph,classes,signal,forced = fixture()
    graph['substrate_node'][0] = -1
    classes['kinase_compatible'][2] = False
    model = Circuit(graph,classes,signal,forced,'balance')
    assert model.signal[2,0]==.5 and model.feedback.nnz==0
    assert model.operations(np.array([1.,0.,0.,0.]),np.zeros(4))[0][1]==1.


def test_causal_sign_and_second_order_convergence():
    model = Circuit(*fixture(),'balance')
    drive = np.array([[0.,0.,0.],[1.,1.,0.],[4.,1.,0.]])
    points = np.array([0.,1.,2.,4.])
    a,b,c = [integrate(model,drive,points,f)['occupancy'] for f in (1,2,4)]
    np.testing.assert_array_equal(a[0],.5)
    assert a[-1,0]>.5 and a[-1,1]>.5 and 0<a.min()<=a.max()<1
    assert abs(a-b).max()>3*abs(b-c).max()
    with pytest.raises(ValueError):
        integrate(model,drive,np.array([0.,5.]))


def test_zero_driver_has_no_spontaneous_response():
    drive = np.array([[0.,0.,0.],[2.,0.,0.]])
    for mode in BANK:
        model = Circuit(*fixture(),mode)
        result = integrate(model,drive,np.array([0.,2.]))
        np.testing.assert_array_equal(result['response'],0.)
        np.testing.assert_array_equal(result['activity'],0.)
        np.testing.assert_array_equal(result['occupancy'],model.p0)


def test_model_controls_and_amplitude():
    params = fixture()
    d = np.array([[0.,0.,0.],[2.,1.,0.]])
    output = outputs(*params,d,d,d,np.array([0.,2.]),np.array([0]),np.array([1]))
    pred,curve,stats = output
    assert set(BANK)<=set(pred)
    np.testing.assert_array_equal(pred['reverse'],-pred['balance'])
    np.testing.assert_array_equal(pred['scale25'],pred['balance']/4)
    assert (pred['balance'][1]>0).any() and stats['precision']<.001
    assert all(v.shape==(2,3) and np.all(v[0]==0.) for v in pred.values())
