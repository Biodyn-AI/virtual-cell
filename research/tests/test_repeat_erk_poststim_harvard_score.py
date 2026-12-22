import numpy as np

from repeat_erk_poststim_harvard_score import compare

def test_conditional_field_estimate_weights_fields_equally():
    methods = ["raw/persistence", "standardized/calibrated_field_adaptation"]
    forecasts = np.array([[0, 1], [0, 1], [0, 1], [2, 0]], dtype=float)
    status = np.array(["unique"] * 4)
    result = compare(np.zeros(4), np.array(["a","a","a","b"]), forecasts, methods,
                     np.array([1.,1.,1.,2.]), status)
    assert result["native"]["method_mae"] == {methods[0]: 1., methods[1]: .5}
    assert result["native"]["paired_gain_95"] == [.5, .5]
    assert result["field_iqr"]["method_mae"] == {methods[0]: .5, methods[1]: .5}
