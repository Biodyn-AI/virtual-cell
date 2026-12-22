import numpy as np
import pytest
from repeat_turnover_babraham_forecast import same_local_roster


def test_writing_any_future_forecast_requires_all_original_query_ids_and_no_held_labels():
    sample = {
        "ids": np.array(["A", "B", "C"]),
        "anchor": np.array([True, False, True]),
        "late_cal": np.array([[0.4, 0.6], [np.nan, np.nan], [np.nan, np.nan]]),
    }
    features = {
        "ids": sample["ids"],
        "test": ~sample["anchor"],
        "train": np.array([True, False, False]),
        "y": np.array([0.5, np.nan, np.nan]),
    }
    same_local_roster(sample, features)
    with pytest.raises(ValueError):
        same_local_roster(sample, features | {"test": np.array([False, True, True])})
    with pytest.raises(ValueError):
        same_local_roster(sample, features | {"y": np.array([0.5, 0.4, np.nan])})
