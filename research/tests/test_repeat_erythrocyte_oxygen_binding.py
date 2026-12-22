import numpy as np
from repeat_erythrocyte_oxygen_binding import binding, individualized, posterior


def test_standard_conditions_and_p50_for_all_five_published_curves():
    gases = np.array([[26.8, 40, 7.4], [100, 40, 7.4], [60, 40, 7.15], [60, 40, 7.6]])
    for model in ["hill", "severinghaus", "kelman", "siggaard", "dash"]:
        sat = binding(gases, model)
        assert 47 < sat[0] < 53
        assert 96 < sat[1] < 100
        assert sat[2] < sat[3]


def test_p50_reconstruction_and_uninformative_reference():
    gases = np.array([[35.0, 40.0, 7.4], [70.0, 42.0, 7.36]])
    for kind in ("hill", "severinghaus", "kelman", "siggaard", "dash"):
        measured = binding(gases, kind, 0.1)
        np.testing.assert_allclose(
            individualized(gases, gases, measured, kind, 1), measured, atol=1e-6
        )
    far = np.array([[475.0, 40.0, 7.4]])
    point = gases[:1]
    near = posterior(point, point, np.array([45.0]), "dash", 0.15, 2.0, False)
    flat = posterior(point, far, np.array([99.9]), "dash", 0.15, 2.0, False)
    assert abs(flat[0] - binding(point, "dash")[0]) < abs(
        near[0] - binding(point, "dash")[0]
    )
