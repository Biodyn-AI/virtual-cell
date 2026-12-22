import hashlib
import json

import numpy as np
import pytest
from repeat_dry_mass_gate import validate_banks


def make_bank(root, site, ids):
    path = root / f"{site}.npz"
    np.savez_compressed(
        path,
        ids=ids,
        names=["ours", "control"],
        values=np.zeros((len(ids), 2)),
        late_mass_pg=np.ones((len(ids), 2)),
    )
    return [path.name, hashlib.sha256(path.read_bytes()).hexdigest()]


def test_gate_requires_both_labs_full_roster_and_unmodified_values(tmp_path):
    refs = {k: make_bank(tmp_path, k, [k + "1"]) for k in ("Brno", "York")}
    path = tmp_path / "joint_seal.json"
    path.write_text(json.dumps({"forecast_banks_sha256": refs, "nominee": "ours"}))
    validate_banks(path, "Brno", {"York1"})
    with pytest.raises(ValueError, match="roster"):
        validate_banks(path, "Brno", {"York2"})
    (tmp_path / "Brno.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        validate_banks(path, "Brno", {"York1"})


def test_changed_source_registry_cannot_open_an_identical_numeric_bank(tmp_path):
    refs = {k: make_bank(tmp_path, k, [k + "1"]) for k in ("Utah", "York")}
    path = tmp_path / "joint_seal.json"
    hashes = {"Utah": "1" * 64, "York": "2" * 64}
    path.write_text(
        json.dumps(
            {
                "forecast_banks_sha256": refs,
                "source_registry_sha256": hashes,
                "nominee": "ours",
            }
        )
    )
    validate_banks(path, "Utah", {"York1"}, {"Utah1"}, hashes)
    with pytest.raises(ValueError, match="registry"):
        validate_banks(path, "Utah", {"York1"}, {"Utah1"}, {"York": "0" * 64})
    with pytest.raises(ValueError, match="Utah numeric"):
        validate_banks(path, "Utah", {"York1"}, {"unknown"}, hashes)


def test_relative_window_donor_bank_cannot_release_either_primary(tmp_path):
    from repeat_dry_mass_gate import require_chronological_receipt

    with pytest.raises(ValueError, match="chronological"):
        require_chronological_receipt(
            tmp_path / "2026-12-07-repeat-dry-mass-treated" / "joint_seal.json",
            "treated",
            "Brno",
        )
    require_chronological_receipt(
        tmp_path
        / "2026-12-07-repeat-dry-mass-treated-chronological"
        / "joint_seal.json",
        "treated",
        "Brno",
    )
