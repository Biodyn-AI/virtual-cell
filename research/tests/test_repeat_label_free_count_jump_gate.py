import numpy as np
import pytest
from repeat_label_free_count_jump_gate import collect_fields


def test_repeated_already_issued_algorithm_is_verified_once_and_conflicts_fail():
    a, b = np.array([5.0, 8.0]), np.array([6.0, 9.0])
    banks = {
        "native_direct": {"original/foo": a, "coupling/real_chapman": b},
        "transfer": {"previous/native/foo": a, "coupling/real_chapman": b},
        "hand_direct": {"original/foo": b},
    }
    field = collect_fields(banks)
    assert set(field) == {
        "previous/native/foo",
        "coupling/real_chapman",
        "hand/original/foo",
    }
    banks["transfer"]["previous/native/foo"] = b
    with pytest.raises(ValueError):
        collect_fields(banks)
