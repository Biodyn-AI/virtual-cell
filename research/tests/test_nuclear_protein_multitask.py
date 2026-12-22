import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nuclear_protein_multitask import donor_predictions


def test_smoothing_uses_only_adjacent_available_dose_neighbors():
    predictions = donor_predictions({0.1: 1, 1: 5, 10: 7}, [0.1, 1, 10], 1)
    assert predictions["matched_donors"] == 5
    assert predictions["smoothed_donors"] == 4.5
    assert donor_predictions({0.1: 1, 10: 7}, [0.1, 1, 10], .1)["smoothed_donors"] == 1
    assert donor_predictions({0.1: 1, 1: 4}, [.1, 1], .1)["smoothed_donors"] == 2
    with pytest.raises(ValueError):
        donor_predictions({0.1: 1}, [.1, 1], 1)


def test_opposite_plex_is_only_input_and_anchor_gap_is_preserved():
    from nuclear_protein_multitask import held_plex
    pairs = {"0.3/R1": 1, "0.3/R2": 3, "1/R1": 100, "3/R1": 9, "3/R2": 7}
    readout = held_plex(pairs, [0.3, 1, 3])
    for direction, expected in (("R1_to_R2", 1), ("R2_to_R1", 3)):
        assert readout[direction]["rows"][0]["predicted"]["smoothed_donors"] == expected
    assert readout["R1_to_R2"]["MAE"]["matched_donors"] == 2
