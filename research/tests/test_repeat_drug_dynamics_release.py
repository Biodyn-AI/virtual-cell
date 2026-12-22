import numpy as np
import pytest
from repeat_drug_dynamics_data import FIELDS
from repeat_drug_dynamics_release import seal, verify


def test_freeze_binds_separate_source_registry_and_historic_choice(tmp_path):
    root = tmp_path
    (root / "development").mkdir()
    (root / "frozen_plan.md").write_text("held")
    (root / "raw_registry.json").write_text('{"sources": {}}')
    (root / "development/choice.json").write_text('{"selected": "rates"}')
    np.savez(root / "development/history_24.npz", actual=[1.0])
    np.savez(root / "found_inputs_24.npz", train_X=[[1.0]])
    np.savez(root / "prefix_24.npz", **{k: np.array(["well"]) for k in FIELDS})
    for n, key in (
        ("rules", "rates"),
        ("published", "dip"),
        ("tabicl", "icl"),
        ("kumo_large", "kumo"),
        ("tabdpt", "dpt"),
    ):
        np.savez(root / (n + "_24.npz"), **{key: [1.0]})
    seal(root, 24)
    manifest = verify(root, 24)
    assert manifest["selected"] == "rates" and manifest["methods"] == 5
    assert "raw_registry.json" in manifest["parts"]
    (root / "raw_registry.json").write_text("changed")
    with pytest.raises(ValueError, match="raw_registry"):
        verify(root, 24)


def test_original_archive_bytes_must_match_source_registry(tmp_path):
    import json
    from repeat_drug_dynamics_data import file_sha
    from repeat_drug_dynamics_release import verify_sources

    (tmp_path / "source").mkdir()
    raw = tmp_path / "source" / "original.bin"
    raw.write_bytes(b"original")
    (tmp_path / "raw_registry.json").write_text(
        json.dumps({"sources": {raw.name: file_sha(raw)}})
    )
    verify_sources(tmp_path)
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="original.bin"):
        verify_sources(tmp_path)
