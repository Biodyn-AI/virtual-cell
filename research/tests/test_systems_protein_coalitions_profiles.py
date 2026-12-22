import numpy as np
from scripts import systems_protein_coalitions_profiles as m


def test_ties_and_rank_geometry():
    query = np.array([[0,0,1,1,5],[0,0,2,1,6],[1,0,3,1,7],[1,0,4,1,8]])
    coarse,fine = m.bins(query)
    np.testing.assert_array_equal(coarse[:,0],[0,0,2,2])
    np.testing.assert_array_equal(fine[:,2],[0,2,3,5])
    np.testing.assert_array_equal(fine[:,1],3)
    np.testing.assert_array_equal(coarse[:,3],1)


def test_all_32_subsets_and_direction():
    rng = np.random.default_rng(515)
    query = rng.integers(0,7,(55,5))
    prediction = rng.normal(size=(55,3))
    for bins in m.bins(query):
        values = m.condition(bins,prediction)
        assert values.shape==(32,55,3)
        for mask,v in enumerate(values):
            match = np.array([(1<<k)&mask for k in range(5)],bool)
            expected = np.stack([prediction[np.all(bins[:,match]==row[match],axis=1)].mean(0) for row in bins])
            np.testing.assert_allclose(v,expected,atol=1.e-13)


def test_linear_pair_and_three_way_share():
    x = np.indices((2,)*5).reshape(5,-1).T
    z = x*2.-1
    y = np.column_stack([z[:,0],z[:,0]*z[:,1],np.prod(z[:,:3],axis=1)])
    expected = np.zeros((16,32,3))
    expected[0,:,0] = y[:,0]
    expected[5,:,1] = y[:,1]
    expected[[5,6,9],:,2] = y[:,2]/3
    np.testing.assert_allclose(m.split(x,y),expected,atol=2.e-15)
    np.testing.assert_allclose(m.split(x,y).sum(0),y,atol=2.e-15)
