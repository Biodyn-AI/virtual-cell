import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_review import check_roles, gene_fractions


def test_each_distinct_peptide_counts_once_across_fractions():
    measurements = [
        [["A", "X", 0.1], ["A", "Y", 0.7], ["B", "X", 0.8]],
        [["A", "X", 0.5], ["B", "X", 0.8]],
    ]
    assert gene_fractions(measurements) == {"A": 0.5}


def test_novelty_role_audit_is_case_insensitive_across_all_labs():
    with pytest.raises(ValueError, match="global"):
        check_roles(np.array(["C14orf1"]), np.array([True]), {"A"}, {"C14ORF1"}, False)
    with pytest.raises(ValueError, match="collision"):
        check_roles(np.array(["B", "b"]), np.array([True, True]), {"A"}, {"A"}, True)
    check_roles(
        np.array(["X", "C14orf1"]),
        np.array([True, False]),
        {"A"},
        {"A", "C14ORF1"},
        True,
    )


def test_remote_review_retries_connection_drop_with_identical_input(monkeypatch):
    import gzip
    import json
    import subprocess

    from repeat_turnover_sparse_review import remote_matches

    checked = []

    def disconnected_side_once(command, **kwargs):
        checked.append(kwargs["input"])
        if len(checked) == 1:
            raise subprocess.CalledProcessError(255, command)
        return subprocess.CompletedProcess(command, 0, stdout=b'["verified"]')

    monkeypatch.setattr(subprocess, "run", disconnected_side_once)
    assert remote_matches("ihor1", "print(1)", [3, 4]) == ["verified"]
    assert checked[0] == checked[1]
    assert json.loads(gzip.decompress(checked[0])) == [3, 4]
