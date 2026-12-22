import hashlib
import json

import numpy as np
import pytest
from repeat_erythrocyte_oxygen_tabdpt import grouped_files, sha


def test_grouped_files_authenticates_all_original_blocks_and_tail(tmp_path):
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({"sizes": [32, 2]}))
    directory = tmp_path / "groups"
    directory.mkdir()
    raw = directory / "group_00.npz"
    np.savez(
        raw,
        block_00=np.zeros((32, 2048), np.float32),
        block_01=np.zeros((2, 2048), np.float32),
    )
    evidence = {
        "source_capture_sha256": sha(capture),
        "output_sha256": sha(raw),
        "ensembles": 8,
        "sizes": {"block_00": 32, "block_01": 2},
    }
    raw.with_suffix(".json").write_text(json.dumps(evidence))
    assert grouped_files(capture, directory) == {0: raw, 1: raw}
    evidence["sizes"] = {"block_00": 32, "block_01": 3}
    raw.with_suffix(".json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="shape"):
        grouped_files(capture, directory)
    evidence["sizes"] = {"block_00": 32, "block_01": 2}
    digest = hashlib.sha256(b"foreign cohort").hexdigest()
    evidence["source_capture_sha256"] = digest
    raw.with_suffix(".json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="receipt"):
        grouped_files(capture, directory)
