"""Portable public interface and paired metric contracts."""

import json
from pathlib import Path

import numpy as np
import pytest

from vhcell.cli import run
from vhcell.paired import assignment, composition

EXAMPLE = Path(__file__).parents[1] / "examples" / "circuit.json"


def test_inactive_network_has_unit_allocation_and_no_change():
    model = json.loads(EXAMPLE.read_text())
    scores = run(model, "zero")
    assert set(scores["genes"]) == {"EARLY", "LATE", "REPRESSED"}
    assert np.allclose(scores["rna_log2"], 0)
    assert np.allclose(scores["protein_log2"], 0)
    assert np.allclose(scores["allocation"], 1)


def test_response_has_signed_rna_and_finite_protein():
    result = run(json.loads(EXAMPLE.read_text()), "full")
    assert result["rna_log2"][-1][result["genes"].index("EARLY")] > 0
    assert result["rna_log2"][-1][result["genes"].index("REPRESSED")] < 0
    assert np.all(np.isfinite(result["protein_log2"]))
    assert len(result["allocation"]) == len(result["minutes"])


def test_bad_edges_and_off_axis_times_are_rejected():
    model = json.loads(EXAMPLE.read_text())
    with pytest.raises(ValueError):
        run(dict(model, minutes=[0, 100000]), "full")
    for bad in [model["transcription"][0], ["A", "EARLY", float("nan")], ["", "B", 1]]:
        with pytest.raises(ValueError):
            run(dict(model, transcription=model["transcription"] + [bad]), "full")


def test_shuffling_matters_even_when_the_mean_wins():
    y = np.array([[0.0, 2.0], [1.0, 1.0]])
    p = np.array([[-2.0, 4.0], [3.0, -1.0]])
    scores = assignment(p, y)
    assert scores["correct"] == pytest.approx(4.0)
    assert scores["random"] == pytest.approx(6.5)
    assert scores["shared_mean"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        assignment(p, y[:1])


def test_rescale_relative_proportions_and_total_bound():
    scores = composition([[0.8, 0.05, 0.15]], [[0.6, 0.1, 0.3]])
    assert scores["rescaled_tv"] == pytest.approx(0)
    assert scores["total_floor"] == pytest.approx(0.2)
    assert scores["original_tv"] == pytest.approx(0.2)
    for p in ([[1.0, 0.0, 0.0]], [[0.3, -0.1, 0.8]], [[1.0, 1.0, 0.0]]):
        with pytest.raises(ValueError):
            composition(p, [[0.5, 0.3, 0.2]])


def test_integer_edges_match_floating_point_edges():
    circuit = json.loads(EXAMPLE.read_text())
    reference = run(circuit)
    for group in ("signaling", "transcription"):
        for edge in circuit[group]:
            edge[2] = int(edge[2])
    assert run(circuit) == reference
