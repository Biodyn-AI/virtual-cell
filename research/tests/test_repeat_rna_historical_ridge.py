import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from repeat_rna_historical_ridge import regularization_path


def test_spectral_solution_matches_separate_fits_and_constant_feature():
    rng = np.random.default_rng(851)
    train = rng.normal(size=(27,7))
    train[:,-1] = 4.
    y = rng.normal(size=27)
    held = rng.normal(size=(4,7))
    held[:,-1] = 11.
    alpha = [1.,10.,100.,1000.]
    scaler = StandardScaler().fit(train)
    expected = [Ridge(a).fit(scaler.transform(train),y).predict(scaler.transform(held)) for a in alpha]
    np.testing.assert_allclose(regularization_path(train,y,held,alpha),np.column_stack(expected),atol=1.e-11)
