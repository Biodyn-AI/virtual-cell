import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_transfer37_score import verify_structure


def test_strict_receipt_covers_both_proposals_and_all_conditions():
    cohorts = {"cambridge", "nagoya", "cambridge_gc7", "nagoya_ko"}
    sites = {s: {"lower": 200, "peptide": 80, "held": 100} for s in cohorts}
    record = {
        "family": 37,
        "nominees": [
            "virtual_cell/calibrated_retention",
            "classical/nominee/half_prior_half_full",
        ],
        "sites": sites,
        "per_nominee_alpha": 0.05 / (37 * 38 * 2),
    }
    verify_structure(record)
    with pytest.raises(ValueError):
        verify_structure(
            record | {"sites": {k: v for k, v in sites.items() if k != "nagoya_ko"}}
        )
    with pytest.raises(ValueError):
        verify_structure(
            record
            | {"per_nominee_alpha": np.nextafter(record["per_nominee_alpha"], 1.0)}
        )


def test_receipt_must_pin_every_issued_budget_and_real_calibration(tmp_path):
    import json

    from repeat_turnover_transfer37_score import required_paths, verify_release

    code = tmp_path / "repro"
    code.mkdir()
    (code / "repeat_turnover_transfer37_score.py").write_text("frozen code\n")
    required = required_paths(tmp_path)
    for entry in (
        "nagoya_local.npz",
        "models/cambridge_classical.npz",
        "peptide/models/cambridge_gc7_time_controls.json",
        "peptide/models/nagoya_ko_kumo_large.npz",
    ):
        assert entry in required
    sites = {
        s: {"lower": 200, "peptide": 80, "held": 100}
        for s in ("cambridge", "cambridge_gc7", "nagoya", "nagoya_ko")
    }
    receipt = {
        "family": 37,
        "nominees": [
            "virtual_cell/calibrated_retention",
            "classical/nominee/half_prior_half_full",
        ],
        "sites": sites,
        "per_nominee_alpha": 0.05 / (37 * 38 * 2),
        "sha256": {p: "omitted" for p in required - {"nagoya_local.npz"}},
    }
    (tmp_path / "release.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="required"):
        verify_release(tmp_path)
