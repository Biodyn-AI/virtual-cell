import numpy as np
import pytest
from repeat_label_free_count_jump_issue import write_forecasts


def test_sealed_forecasts_refuse_changed_values_or_row_order(tmp_path):
    field = {"direct": np.array([4.0, 9.0]), "other": np.array([3.0, 8.0])}
    write_forecasts(tmp_path, ["x", "z"], field)
    write_forecasts(tmp_path, ["x", "z"], field)
    with pytest.raises(ValueError):
        write_forecasts(
            tmp_path,
            ["x", "z"],
            {"direct": np.array([4.0, 8.0]), "other": np.array([3.0, 8.0])},
        )
    with pytest.raises(ValueError):
        write_forecasts(tmp_path, ["z", "x"], field)
