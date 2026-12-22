import numpy as np
from sklearn.neighbors import KNeighborsRegressor

from scripts.repeat_rna_two_clock_blend import neighbor_mean


def test_exact_duplicate_matches_and_weighted_distances_agree_with_sklearn():
    train = np.r_[np.arange(39,dtype=float),0.][:,None]
    target = np.arange(40,dtype=float)/40
    query = np.array([[0.],[8.3],[27.2]])
    expected = KNeighborsRegressor(n_neighbors=32,weights='distance').fit(train,target).predict(query)
    np.testing.assert_allclose(neighbor_mean(train,target,query),expected,rtol=0,atol=1e-14)

