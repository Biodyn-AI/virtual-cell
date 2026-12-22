import numpy as np
import pandas as pd
import pytest
from repeat_native_growth_fit import shape_packet, wide


def test_shape_packet_trains_only_on_observed_joint_prefix():
    counts = np.asarray([10.0 + np.arange(25), 20.0 + 2 * np.arange(25)])
    a = shape_packet(counts, np.array(["a", "b"]), np.array(["X", "X"]))
    assert a["train_X"].shape[1] == a["test_X"].shape[1]
    assert len(a["train_y"]) == len(a["train_prior"]) > 2
    assert a["test_X"].shape[0] == 2
    assert 24 == max(a["train_end"])
    assert np.isfinite(a["test_X"]).all()


def test_repeated_well_and_interventions_do_not_enter_a_primary_wide_table():
    keys = {
        "site": "Leiden",
        "acquisition": "d",
        "line": "MCF7",
        "condition": "medium",
        "physical_group": "B3",
        "role": "primary",
    }
    f = pd.DataFrame([{**keys, "hour": h, "count": h + 1} for h in range(25)])
    w = wide(f)
    assert w.shape[0] == 1 and w["count24"].item() == 25
    with pytest.raises(ValueError):
        wide(pd.concat([f, f.iloc[[0]]]))
    with pytest.raises(ValueError):
        wide(pd.concat([f, f.iloc[[0]].assign(hour=36)]))
