import numpy as np
import pytest
from repeat_dense_growth_control_shift import control_reference


def test_ratio_uses_original_matched_controls_and_native_means():
    controls = [(1.0, 9.0), (4.0, 4.0)]
    assert control_reference(controls) == pytest.approx(np.log2((6.5 + 1) / (2.5 + 1)))
    with pytest.raises(ValueError):
        control_reference([])
    with pytest.raises(ValueError):
        control_reference([(0, -2)])
