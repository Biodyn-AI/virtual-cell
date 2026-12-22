import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_portfolio_cold import compare, staged


def test_comparison_checks_labels_shapes_and_all_numbers():
    assert compare({"lab": ["A", 1.0]}, {"lab": ["A", 1.0 + 1e-14]}) < 1e-12
    for wrong in (
        {"lab": ["B", 1.0]},
        {"lab": ["A"]},
        {"labs": ["A", 1.0]},
        {"lab": ["A", 1.01]},
    ):
        with pytest.raises(ValueError):
            compare({"lab": ["A", 1.0]}, wrong)


def test_replay_never_links_archived_score_for_output(tmp_path):
    source = tmp_path / "archive"
    source.mkdir()
    (source / "input").write_text("frozen")
    (source / "scores.json").write_text("previous")
    out = tmp_path / "scratch"
    staged(source, out, {"scores.json"})
    assert not (out / "scores.json").exists()
    (out / "scores.json").write_text("new")
    assert (source / "scores.json").read_text() == "previous"
    assert (out / "input").read_text() == "frozen"
