import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_phenopop_bank import assemble_budget, verify_fit


def example(treated, rate, control_initial):
    curve = {
        "id": treated,
        "control": "vehicle",
        "counts": [[control_initial, 4]] * 5,
        "doses": [0, 0.1],
    }
    parameters = [rate, 1, 2, 1]
    pair = (np.array([control_initial, 4]) * np.exp(72 * rate)).tolist()
    fit = {
        "id": treated,
        "control": "vehicle",
        "budget": 8,
        "selected": 1,
        "native": {
            "1": {"finite": True, "parameters": parameters},
            "2": {"finite": True, "parameters": [0.2] + parameters * 2},
        },
        "future": [pair, pair, pair],
    }
    return curve, fit


def test_controls_use_median_of_native_counts_and_keep_nonapplicable_group_missing():
    groups = pd.DataFrame(
        {"group_id": ["vehicle", "drug1", "drug2", "combo"], "count48": [8, 4, 4, 7]}
    )
    curves, fits = zip(example("drug1", 0, 8), example("drug2", np.log(3) / 72, 8))
    counts, estimates, coverage = assemble_budget(groups, curves, fits, 8)
    np.testing.assert_allclose(counts[0, :3], [16, 4, 12])
    assert np.isnan(counts[:, 3]).all()
    assert np.allclose(estimates[:, 0], np.log2(17 / 9))
    assert coverage["valid_treated_per_method"] == [2, 2, 2]


def test_parameter_validation_rejects_mismatched_component_and_swapped_fit():
    curve, fit = example("drug", 0, 8)
    fit["future"][1] = [8, 1]
    with pytest.raises(ValueError, match="parameters"):
        verify_fit(curve, fit, 8)
    fit["id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        verify_fit(curve, fit, 8)
