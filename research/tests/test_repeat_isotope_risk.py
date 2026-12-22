import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_isotope_risk import predict, predict_file


def test_shared_channel_response_and_prediction_without_held_outcomes(tmp_path):
    anchor = {
        "role": "anchor",
        "reference": [0.2, 0.4, 0.4],
        "zero": 0.3,
        "observed": [0.3, 0.56, 0.14],
    }
    target = {"role": "held", "reference": [0.2, 0.4, 0.4], "zero": 0.6}
    payload = {
        "lab": {"panel": {f"a{i}": anchor for i in range(3)} | {"target": target}}
    }
    source = tmp_path / "inputs.json"
    destination = tmp_path / "predictions.json"
    source.write_text(json.dumps(payload))
    predict_file(source, destination)
    observed = json.loads(destination.read_text())["lab"]["target"]
    np.testing.assert_allclose(observed, [0.6, 0.32, 0.08], atol=0.001)


def test_full_unlabeled_target_and_invalid_calibration():
    target = {"reference": [0.4, 0.4, 0.2], "zero": 1.0}
    anchor = {"reference": [0.5, 0.3, 0.2], "zero": 0.6, "observed": [0.6, 0.3, 0.1]}
    np.testing.assert_array_equal(predict(target, [anchor] * 3), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        predict(target, [dict(anchor, observed=[0.6, 0.4])] * 3)


def test_penalty_shrinks_extreme_response():
    anchor = {"reference": [0.2, 0.3, 0.5], "zero": 0.2, "observed": [0.2, 0.79, 0.01]}
    target = {"reference": [0.2, 0.3, 0.5], "zero": 0.2}
    assert (
        predict(target, [anchor] * 3, penalty=0.01)[1]
        < predict(target, [anchor] * 3, penalty=0.001)[1]
    )
    with pytest.raises(ValueError):
        predict(target, [anchor] * 3, penalty=-1)
