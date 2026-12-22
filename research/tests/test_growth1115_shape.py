import joblib
import numpy as np
from scipy.optimize import minimize

from scripts import growth1115 as original
from scripts import growth1115_shape as shape


def grid(site="A", shift=0.0):
    x = np.array([0.0, 1.0, 2.0, 4.0])
    response = np.outer([100.0, 90.0, 95.0, 40.0], [100.0, 90.0, 70.0, 30.0]) / 100
    response[1:, 1:] += shift
    return original.Grid(site, "a", "p", x, x.copy(), response)


def test_projection_matches_direct_constrained_fit():
    # Solve the tiny reference problem without a specialized shape algorithm.
    raw = np.array([[4.0, 7.0, 6.0], [7.0, 1.0, 0.0], [3.0, 9.0, 5.0]])
    constraints = np.vstack([np.diff(np.eye(9).reshape(3, 3, 9), axis=k).reshape(-1, 9) for k in (0, 1)])
    fit = minimize(
        lambda y: np.sum((y - raw.ravel()) ** 2),
        raw.ravel(),
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda y: -constraints @ y},
    )
    assert fit.success
    np.testing.assert_allclose(shape.project(raw), fit.x.reshape(raw.shape), atol=1e-5)
    np.testing.assert_allclose(shape.project(shape.project(raw)), shape.project(raw), atol=1e-7)


def test_linear_decreasing_margins_are_preserved():
    values = np.array([100.0, 75.0, 50.0, 25.0])
    np.testing.assert_allclose(shape.smooth(values), values)


def test_query_interiors_cannot_enter_predicted_surface(tmp_path):
    train = [grid("B", 5.0), grid("C", 1.0)]
    fit = shape.fit_models(train)
    expected = shape.predict(fit, grid())
    np.testing.assert_allclose(expected["shape"], shape.predict(fit, grid(shift=1000))["shape"])
    file = tmp_path / "weights.joblib"
    joblib.dump(fit, file)
    reload = joblib.load(file)
    received = grid()
    restored = shape.from_margins(received.x, received.y, received.response[:, 0], received.response[0])
    assert np.isnan(restored.response[1:, 1:]).all()
    np.testing.assert_allclose(shape.predict(reload, restored)["shape"], expected["shape"])
