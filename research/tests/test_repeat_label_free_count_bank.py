import json
from pathlib import Path

import pytest
from repeat_label_free_count_bank import read_stream, seal_family
from repeat_label_free_count_issue import digest


def test_read_native_checks_method_and_duplicate(tmp_path):
    p = tmp_path / "field.jsonl"
    row = {
        "id": "Seattle/f",
        "image_sha256": "0" * 64,
        "features": {
            "native_count_cyto3_d30": 2,
            "native_area_cyto3_d30": 0.1,
            "style_cyto3_0": 1.0,
        },
        "backend": "mps",
    }
    p.write_text(json.dumps(row) + "\n")
    out = read_stream(p, "cyto3", 30)
    assert list(out) == ["Seattle/f"]
    with pytest.raises(ValueError):
        read_stream(p, "livecell_cp3", 30)
    p.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        read_stream(p, "cyto3", 30)


def test_joint_freeze_validates_nested_receipts_and_native_counts(tmp_path):
    methods = tmp_path / "stages/handcrafted"
    methods.mkdir(parents=True)
    reg = tmp_path / "source_roster.json"
    reg.write_text("[]")
    a = tmp_path / "inputs.json"
    a.write_text("[]")
    inner = methods / "seal.json"
    inner.write_text(
        json.dumps(
            {
                "files": {"inputs.json": digest(a)},
                "source_roster": digest(reg),
                "nominee": "n",
            }
        )
    )
    out = seal_family(
        tmp_path, {"handcrafted": inner}, "handcrafted", {"source_roster.json": reg}
    )
    assert out["nominee"] == "n" and out["files"]["inputs.json"] == digest(a)
    a.write_text("changed")
    with pytest.raises(ValueError):
        seal_family(
            tmp_path, {"handcrafted": inner}, "handcrafted", {"source_roster.json": reg}
        )
    with pytest.raises(ValueError):
        seal_family(tmp_path, {"handcrafted": Path("/tmp/else")}, "missing", {})


def test_joint_freeze_refuses_missing_historical_or_published_bank(tmp_path):
    from repeat_label_free_count_bank import joint

    (tmp_path / "source_roster.json").write_text("[]")
    with pytest.raises((ValueError, FileNotFoundError)):
        joint(tmp_path)
