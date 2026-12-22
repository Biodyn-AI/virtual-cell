import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.repeat_nci_logistic_replay import physical_logistic


def test_independent_convex_solution_matches_regularized_classification_with_constant_feature():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(341, 6))
    x[:, -1] = 3
    labels = rng.uniform(size=len(x)) < 1 / (1 + np.exp(.7 - x[:, 0] + .3*x[:, 1]))
    q = x[:27] * .6
    scaler = StandardScaler().fit(x)
    native = LogisticRegression(C=.25, solver="lbfgs", tol=1e-12, max_iter=2000).fit(scaler.transform(x), labels)
    replay = physical_logistic(x, labels, q)
    np.testing.assert_allclose(replay["probabilities"], native.predict_proba(scaler.transform(q))[:, 1], atol=1e-7)
    assert replay["max_gradient"] < 1e-8
