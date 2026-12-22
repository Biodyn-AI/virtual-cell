import numpy as np
from repeat_erythrocyte_oxygen_literature import clinical_curves
from scipy.special import expit, logit


def test_published_shift_matches_original_37_degree_reference_and_notebook():
    # The physical reference for this equation is 7 kPa and 86.7 percent saturation.
    gases = np.array([[7 / 0.133322368, 5.33 / 0.133322368, 7.4]])
    predictions = clinical_curves(gases)
    assert np.isclose(predictions["base"][0], 86.7)
    for name, shift in {
        "table_01": 0.3045 * 7.4 - 0.0660 * 37 + 0.0292 * 7,
        "notebook_01": 0.30447 * 7.4 - 0.00604 * 37 + 0.02916 * 7,
        "table_07": 0.3216 * 7.4 - 0.0641 * 37 + 0.0009 * 7**2,
    }.items():
        expected = 100 * expit(
            logit(0.867) - shift + (3.5 + shift) * np.tanh(-0.5342857 * shift)
        )
        np.testing.assert_allclose(predictions[name], [expected], rtol=1e-14)
    assert len(predictions) == 15


def test_original_and_expanded_fields_stay_identifiable():
    from repeat_erythrocyte_oxygen_scoring import score_panel

    names = ["nominee", "older", "without_reference/older", "ucl_2025/base"]
    forecasts = np.array([[8.0, 7.0], [6.0, 6.0], [4.0, 4.0], [5.0, 5.0]])
    report = score_panel(
        np.array([5.0, 5.0]), forecasts, np.array(["a", "b"]), names, "nominee", 30
    )
    assert report["pre_literature_field"]["strongest"] == "older"
    assert report["ucl_2025"]["strongest"] == "ucl_2025/base"
    assert report["all"]["strongest"] == "ucl_2025/base"
