import numpy as np
import pytest

from repeat_area_repeat_reader import two_readers


def test_require_both_independent_readings_and_handle_ambiguous_points():
    first = np.array([1] * 14 + [0] * 16 + [-1] * 2)
    second = np.array([1] * 14 + [0] * 18)
    same = np.array([1] * 14 + [0] * 18)
    w = np.ones(32)
    result = two_readers(first, second, same, w)
    assert result["accepted"] and result["joint_classifiable"] == 30
    assert result["agreement_on_joint_classifiable"] == 1
    assert result["raw_agreement"] == 30 / 32
    assert not two_readers(first, 1 - second, same, w)["accepted"]
    with pytest.raises(ValueError):
        two_readers(first, [2] * 32, same, w)
