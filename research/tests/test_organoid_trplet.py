from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_trplet import top_features, fit_one


def test_feature_set_matches_literal_author_ranking_including_ties():
    x=np.array([[0,0,1,1],[1,-1,1,0],[2,-2,1,-1],[3,-3,1,0],[4,-4,1,1]],float)
    y=np.array([0,2,1,3,5],float)
    z=StandardScaler().fit_transform(x)
    with np.errstate(divide='ignore',invalid='ignore'):
        ref=np.array([abs(np.corrcoef(y,z[:,j])[0,1]) for j in range(z.shape[1])])
    cutoff=sorted(ref[np.isfinite(ref)],reverse=True)[0]
    idx=top_features(z,y,1)
    np.testing.assert_array_equal(idx,np.flatnonzero(ref>=cutoff))
    assert idx.tolist()==[0,1]


def test_author_ridge_is_fitted_on_the_selected_training_columns():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(38,17));y=x[:,3]*2-x[:,2]*.3+rng.normal(size=38)*.01
    ss=StandardScaler().fit(x);a=ss.transform(x);q=ss.transform(x[:5]+.05)
    idx=top_features(a,y,3)
    expected=Ridge(alpha=.01).fit(a[:,idx],y).predict(q[:,idx])
    np.testing.assert_allclose(fit_one(a,y,q,'N3_ridge_regression'),expected)


def test_refuse_an_unknown_author_model_type_or_unavailable_feature_count():
    import pytest
    x=np.arange(20).reshape(10,2).astype(float);y=x[:,0]
    with pytest.raises(ValueError):fit_one(x,y,x,'N1_unknown')
    with pytest.raises(ValueError):top_features(x,y,3)


def test_kernel_acceleration_reproduces_official_linear_and_radial_svr():
    from sklearn.svm import SVR
    rng=np.random.default_rng(411)
    x=StandardScaler().fit_transform(rng.normal(size=(90,300)))
    y=x[:,:3].sum(1)*.2
    q=x[:8]+rng.normal(size=(8,300))*.04
    for family,kernel in [('SVR','rbf'),('linear_SVR','linear')]:
        cols=top_features(x,y,250)
        expected=SVR(kernel=kernel).fit(x[:,cols],y).predict(q[:,cols])
        actual=fit_one(x,y,q,'N250_'+family)
        np.testing.assert_allclose(actual,expected,atol=1e-6)


def test_batched_feature_selection_matches_single_and_literal_results():
    from organoid_trplet import strengths
    rng=np.random.default_rng(213)
    x=StandardScaler().fit_transform(rng.normal(size=(51,172)))
    y=rng.normal(size=(51,6));q=x[:3]
    scores=strengths(x,y,np.linalg.norm(x-x.mean(0),axis=0))
    for j in [0,4]:
        np.testing.assert_allclose(fit_one(x,y[:,j],q,'N20_ridge_regression',scores=scores[:,j]),
                                   fit_one(x,y[:,j],q,'N20_ridge_regression'))
def test_sanger_recipe_matches_the_prior_equal_training_implementation():
    from organoid_fitness_published import trplet
    from organoid_trplet_equal_training import scaled_features, predict_targets

    rng = np.random.default_rng(814)
    train = rng.normal(size=(18, 175))
    query = rng.normal(size=(5, 175))
    target = rng.normal(size=(18, 3))
    train[:, 7] = 4
    tissues = np.repeat(['A', 'B', 'C'], 6)
    query_tissues = ['A', 'C', 'D', 'B', 'C']
    scaled, scaled_query = scaled_features(train, query, tissues, query_tissues)
    actual = predict_targets(scaled, scaled_query, target, 140)
    expected = trplet(train, target, query, tissues, query_tissues, n_features=140)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
