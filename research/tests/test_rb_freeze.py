"""Ensure division scores use the registered donor material and acquisition geometry."""
from hashlib import sha256
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_lineage_division as division
from lineage_clock import load, save
from sister_clock_transfer import evaluate


@pytest.fixture
def donor_run(tmp_path, monkeypatch):
    for arm, count in (("PBS", 2), ("EGF", 3), ("HGF", 5)):
        for index in range(1, count + 1):
            (tmp_path / f"{arm}_{index}.csv").write_text(f"{arm} {index}\n")
    monkeypatch.setattr(division, "views", lambda path: [{"field": path.stem}])
    coefficients = {name: [0.] * length for name, length in
                    [("constant", 1), ("age", 4), ("age_time_ligand", 6), *((s, 7) for s in division.SIGNALS)]}
    monkeypatch.setattr(division, "fit_donor", lambda rows, signal: coefficients)
    monkeypatch.setattr(division, "predict", lambda rows, signal, fitted, donors: {})
    monkeypatch.setattr(division, "assess", lambda rows, predictions: {})
    for suffix in ("", "_tight"):
        signals = tmp_path / f"rb_lineage_native{suffix}.json.gz"
        save(signals, {"tolerance": suffix})
        for arm in ("EGF", "HGF"):
            save(tmp_path / f"rb_lineage_fit_{arm.lower()}{suffix}.json.gz", division.run(tmp_path, signals, arm))
    def forbid_fitting(*args):
        pytest.fail("Scoring refitted the donor coefficients")
    monkeypatch.setattr(division, "fit_donor", forbid_fitting)
    return tmp_path


@pytest.mark.parametrize("suffix", ["", "_tight"])
def test_scoring_loads_matching_fit_without_refitting(donor_run, suffix):
    signals = donor_run / f"rb_lineage_native{suffix}.json.gz"
    saved = {arm: donor_run / f"rb_lineage_fit_{arm.lower()}{suffix}.json.gz" for arm in ("EGF", "HGF")}
    automatic = division.run(donor_run, signals)
    explicit = division.run(donor_run, signals, fit_egf=saved["EGF"], fit_hgf=saved["HGF"])
    assert automatic == explicit
    for train, held in (("EGF", "HGF"), ("HGF", "EGF")):
        assert automatic["folds"][held]["fitted"] == load(saved[train])["folds"][held]["fitted"]


@pytest.mark.parametrize("change", ["wrong_arm", "wrong_fields", "changed_donor", "added_recipient", "changed_signal"])
def test_scoring_rejects_inconsistent_fit_provenance(donor_run, change):
    signals = donor_run / "rb_lineage_native.json.gz"
    egf = donor_run / "rb_lineage_fit_egf.json.gz"
    original = load(egf)
    if change == "wrong_arm":
        original = load(donor_run / "rb_lineage_fit_hgf.json.gz")
    elif change == "wrong_fields":
        original["folds"]["HGF"]["training_fields"].append("HGF_1")
    elif change == "changed_donor":
        (donor_run / "PBS_1.csv").write_text("replacement\n")
    elif change == "added_recipient":
        original["source_sha256"]["HGF_1.csv"] = "a" * 64
    else:
        save(signals, {"tolerance": "replacement"})
    invalid = donor_run / "invalid.json.gz"
    save(invalid, original)
    with pytest.raises(ValueError, match="Frozen donor"):
        division.run(donor_run, signals, fit_egf=invalid)


def test_scoring_rejects_changed_acquisition_geometry_before_opening_movies(tmp_path):
    geometry = tmp_path / "lfct_healthy_acquisition_clocks.json.gz"
    save(geometry, {"width_um": 100})
    frozen = tmp_path / "donors.json.gz"
    save(frozen, {"source_sha256": {geometry.name: sha256(geometry.read_bytes()).hexdigest()}})
    save(geometry, {"width_um": 200})
    with pytest.raises(ValueError, match="geometry"):
        evaluate(tmp_path, tmp_path, frozen, sha256(frozen.read_bytes()).hexdigest())
