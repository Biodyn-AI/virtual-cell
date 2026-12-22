import numpy as np
from repeat_p21_population_transport import population_ranks,marginal_curves,rank_features,invert,predict_ranks


def test_tied_population_ranks_are_permutation_equivariant():
    x=np.array([[1.,2.],[1,5],[3,5],[4,7]])
    r=population_ranks(x)
    np.testing.assert_equal(r[:,0],[.25,.25,.625,.875])
    order=[3,0,2,1]
    np.testing.assert_equal(population_ranks(x[order]),r[order])
    np.testing.assert_allclose(rank_features(np.tile(r[order],(1,3))),rank_features(np.tile(r,(1,3)))[order])


def test_constant_fluorescence_and_affine_units():
    rng=np.random.default_rng(413);grid=np.linspace(.01,.99,51)
    z=rng.normal(size=(90,16)).cumsum(1)+20
    curves=marginal_curves(np.quantile(z,grid,axis=0))
    transformed=marginal_curves(np.quantile(7*z+5,grid,axis=0))
    for k in curves:
        np.testing.assert_allclose(transformed[k],7*curves[k]+5,atol=1e-8)
        assert np.all(np.diff(curves[k])>=0)
    fixed=marginal_curves(np.ones((10,16))*34)
    for v in fixed.values():np.testing.assert_allclose(v,34,atol=1e-9)
    ranks=np.array([[.2,.3,.8],[0,.5,1]])
    np.testing.assert_allclose(invert(ranks,np.array([0,.5,1]),np.array([10,14,18])),10+8*ranks)


def test_same_cell_windows_excluded_from_all_knn_candidates():
    rng=np.random.default_rng(3);x=rng.normal(size=(45,4));indices=np.arange(len(x))
    sampled=np.concatenate([x,x]);lookup=np.tile(indices,2)
    traces=predict_ranks(sampled,np.zeros(len(lookup)),lookup,x,indices,initial=np.full(len(x),.4),neighbors=8)
    np.testing.assert_allclose(traces,.4)
