from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_compact_model_requires_assay_baseline_and_changes_with_receptor():
    from predict_acute_signal import predict

    cell = {"subtype": "normal", "controls": {"pErk": 8}, "abundances": {"ErbB1": 4}}
    fit = {
        "fields": ["ErbB1"],
        "median": [0.0] * 6,
        "center": [0.0] * 6,
        "scale": [1.0] * 6,
        "coefficients": [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 6,
        "intercepts": [0.0] * 6,
    }
    block = {
        "fits": {"basal": fit, "receptor": fit, "all_basal": fit},
        "donor_choice": "receptor",
    }
    assert predict(block, cell, "pErk")["donor_chosen"] == [2.0] * 6
    with pytest.raises(ValueError):
        predict(block, {**cell, "controls": {}}, "pErk")


def test_all_held_mcf10a_curves_reproduce_from_basal_inputs_only():
    import gzip
    import json

    from predict_acute_signal import predict

    results = Path(__file__).resolve().parents[1] / "results"
    with gzip.open(results / "acute_signal_coefficients.json.gz", "rt") as stream:
        compact = json.load(stream)
    with gzip.open(results / "acute_signal_pooling.json.gz", "rt") as stream:
        independent_fit = json.load(stream)
    counts = {}
    for assay, record in independent_fit.items():
        profile = compact["MCF10A_profile"][assay]
        counts[assay] = 0
        for row in record["rows"]:
            if row["cell"] != "MCF 10A" or row["split"] != "leave_cell":
                continue
            block = compact["fits"][assay][row["ligand"]][row["marker"]]
            predictions = predict(block, profile, row["marker"])
            for method, scores in predictions.items():
                assert scores == pytest.approx(row["scores"][method], abs=1e-11, rel=0)
            counts[assay] += len(predictions["receptor"])
    assert counts == {"ELISA": 180, "microscopy": 180}
