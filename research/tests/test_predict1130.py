import numpy as np
import pytest
from scripts.predict1130 import predict


def test_with_and_without_citrate():
    x = [.4, .1, .2, .3, .6, .1, .1, .1, .1]
    direct = predict(x)
    assert len(direct) == 7 and min(direct) >= 0
    np.testing.assert_allclose(sum(direct), 1.)
    np.testing.assert_allclose(predict(x + [1-direct[0]]), direct, atol=1e-14)
    measured = predict(x + [.3])
    np.testing.assert_allclose(measured[0], .7)


@pytest.mark.parametrize('bad', [[1.]*10, [0.]*9, [0.]*11, [np.nan]*10, [-.1]*9])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        predict(bad)
