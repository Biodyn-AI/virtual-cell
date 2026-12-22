import numpy as np
from scripts import protein1070_issue as model


def test_tied_cutoff_includes_all_equal_neighbors_without_self_links():
    x = np.zeros((29,6))
    p = model.transition(x).toarray()
    np.testing.assert_allclose(p,np.eye(29)*.5+(1.-np.eye(29))/56.)
    np.testing.assert_allclose(p.sum(1),1.)


def test_graph_is_order_equivariant_and_unconnected_cells_do_not_mix():
    z = np.r_[np.zeros((25,2)),np.ones((25,2))]
    p = model.transition(z)
    np.testing.assert_allclose(p@z,z)
    x = np.random.default_rng(16).normal(size=(155,11))
    ix = np.random.default_rng(77).permutation(len(x))
    np.testing.assert_allclose(model.transition(x[ix]).toarray(),model.transition(x).toarray()[ix][:,ix])


def test_neighbor_features_have_correct_dimensions_and_basic_control():
    rng = np.random.default_rng(17)
    a,b,p,q = rng.random((49,6)),rng.random((49,6)),rng.random((7,49,6)),rng.random((49,5))
    feats = model.design(a,b,p,q)
    assert len(feats)==10 and all(x.shape==(49,6,18) for x in feats)
    for x in feats:
        np.testing.assert_allclose(x.mean(0),0.,atol=2.e-15)
    np.testing.assert_array_equal(feats[2][:,:,3:],0.)
    np.testing.assert_array_equal(feats[8][:,:,8:],0.)
    np.testing.assert_allclose(feats[0][:,:,:3],feats[2][:,:,:3])
    assert np.abs(feats[0]-feats[9]).max()>.01
    fixed = model.design(a,b,p,q+2.)
    np.testing.assert_allclose(fixed[0],feats[0])
