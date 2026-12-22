from decimal import Decimal

import numpy as np
import pytest

from scripts.repeat_three_drug_assay_feasibility import check_dual


def test_common_label_cannot_help_two_opposing_forecasts_at_once():
    # Forecasts 0 and 1 flank the nominee 0.5. Under every physical ordering
    # their equally weighted Brier disadvantage is exactly 0.25 per drug pair.
    forecasts = np.tile([.5, 0., 1.], (2, 3, 1))
    orders = np.array([[0.] * 3, [.5] * 3, [1.] * 3])
    out = check_dual(forecasts, orders, 0, [1, 1], 0)
    assert out == Decimal("0.25")


def test_certificate_weights_must_define_a_probability_measure():
    forecasts = np.tile([.5, .2, .9], (2, 3, 1))
    orders = np.array([[0.] * 3, [1.] * 3])
    for weights in ([0, 0], [1, -1], [1.25, 2]):
        with pytest.raises(ValueError):
            check_dual(forecasts, orders, 0, weights, 0)
