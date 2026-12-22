import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_babraham_workflow import early_name, search_config


def test_native_workflow_only_accepts_registered_early_files():
    r = {
        "physical_runs": {
            "6": {"A": "Human-02_DIA.raw"},
            "24": {"A": "Human-03_DIA.raw"},
        }
    }
    assert early_name(r, "A") == "Human-02_DIA.raw"
    with pytest.raises(ValueError):
        early_name(
            {
                "physical_runs": {
                    "6": {"A": "Human-03_DIA.raw"},
                    "24": {"A": "Human-03_DIA.raw"},
                }
            },
            "A",
        )
    c = search_config()
    assert c["general"]["transfer_step_enabled"] is False
    assert c["general"]["mbr_step_enabled"] is False
    assert c["library_prediction"]["variable_modifications"] == ""
    assert c["fdr"]["fdr"] == 0.01


def test_registered_external_runtime_requires_matching_dependency_lock(tmp_path):
    import hashlib
    import json

    from repeat_turnover_babraham_workflow import executable

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    assert executable(runtime) == runtime / "env/bin/python"
    declared = tmp_path / "image" / "env/bin/python"
    declared.parent.mkdir(parents=True)
    declared.write_text("test launcher")
    lock = runtime / "alphadia.lock"
    lock.write_text("alphadia==2.5.0\n")
    receipt = {
        "python": str(declared),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
    }
    (runtime / "deployment.json").write_text(json.dumps(receipt))
    assert executable(runtime) == declared
    lock.write_text("different")
    with pytest.raises(ValueError):
        executable(runtime)


def test_only_the_sealed_sequence_library_can_be_reused_in_independent_cultures(
    tmp_path,
):
    import hashlib
    import json

    from repeat_turnover_babraham_workflow import reference_library

    assert reference_library(tmp_path, "A") is None
    assert reference_library(tmp_path, "B") is None
    folder = tmp_path / "source" / "predicted_library"
    folder.mkdir(parents=True)
    lib = folder / "human_reference.hdf"
    lib.write_bytes(b"sequence-only reference")
    digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    reference = {
        "library_sha256": digest,
        "native_search_inputs": 0,
        "origin": "FASTA and public PeptDeep weights",
        "alpha_config": search_config(),
        "dataset_calibration": False,
    }
    (folder / "receipt.json").write_text(json.dumps(reference))
    assert reference_library(tmp_path, "B") == lib
    reference["dataset_calibration"] = True
    (folder / "receipt.json").write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="sequence"):
        reference_library(tmp_path, "C")
    reference["dataset_calibration"] = False
    (folder / "receipt.json").write_text(json.dumps(reference))
    lib.write_bytes(b"changed")
    with pytest.raises(ValueError, match="sequence"):
        reference_library(tmp_path, "B")
