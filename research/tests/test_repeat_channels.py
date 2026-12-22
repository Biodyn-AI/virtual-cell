from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_channels import transport, predict
from repeat_channels_data import assign


def test_transport_preserves_mass_and_endpoints():
    np.testing.assert_allclose(transport([0.2, 0.7, 0.1], 3), [0.2, 0.7, 0.1])
    np.testing.assert_allclose(transport([0, 1], 4), [0, 0, 0, 1])
    assert sum(transport([0.3, 0.7], 5)) == pytest.approx(1)


def test_panel_is_stable_and_singletons_are_held():
    names = ["adp", "amp", "atp", "gssg"]
    assert assign(names) == assign(list(reversed(names)))
    assert assign(names)["gssg"] == "held"
    assert list(assign(names).values()).count("anchor") == 2


def test_predictions_obey_measured_budget_and_ignore_any_held_answers():
    panel = {
        n: {
            "class": "nucleotide",
            "skeleton": "adenine",
            "reference": [0.3, 0.2, 0.5],
            "zero": 0.1,
            "observed": [0.1, 0.2, 0.7],
        }
        for n in ["a", "b", "c", "d", "x"]
    }
    methods, settings = predict(panel, ["a", "b", "c", "d"], ["x"])
    del panel["x"]["observed"]
    clean, _ = predict(panel, ["a", "b", "c", "d"], ["x"])
    for k, v in methods["x"].items():
        np.testing.assert_array_equal(v, clean["x"][k])
        assert sum(v) == pytest.approx(1)
        if k != "full_control":
            assert v[0] == pytest.approx(0.1)
            assert min(v) >= 0
