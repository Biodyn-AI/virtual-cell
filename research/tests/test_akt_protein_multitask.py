"""Separate information available on the two axes from the held-out dose-time rectangle."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from akt_protein_multitask import held_surface


def test_empirical_product_recovers_separable_dose_and_clock_response():
    measured = [[0, 0, 0], [0, 4, 2], [0, 8, 4]]
    native = [[0, 0, 0], [0, 8, 4], [0, 16, 8]]
    record, = held_surface(measured, native, [0, 1, 3], [0, 5, 10], 1, 5)
    assert (record["dose"], record["minute"], record["observed"]) == (3, 10, 1)
    assert record["predictions"]["separable"] == 1
    assert record["predictions"]["native_interaction"] == 1


def test_target_observation_cannot_change_predictions():
    biological = [[0, 0, 0], [0, 4, 3], [0, 9, 100]]
    native = [[0, 0, 0], [0, 1, .8], [0, 2, 1.9]]
    a, = held_surface(biological, native, [0, 1, 3], [0, 5, 10], 1, 5)
    biological[2][2] = -99
    b, = held_surface(biological, native, [0, 1, 3], [0, 5, 10], 1, 5)
    assert a["predictions"] == b["predictions"]
    assert a["observed"] != b["observed"]
    assert a["predictions"]["native_interaction"] > a["predictions"]["separable"]
    with pytest.raises(ValueError):
        held_surface(biological, native, [0, 1, 3], [0, 5, 10], 0, 5)


def test_sparse_forecast_operates_on_supplied_axes_alone():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from vhcell.protein_response_surface import predict_from_axes
    forecast = predict_from_axes({0.1: 0.2, 1: 2}, {5: 2, 10: 3}, 1, 5)
    assert forecast[0.1][10] == pytest.approx(0.3)
    # Negative background-subtracted observations are retained as noise, not clipped.
    assert predict_from_axes({0.1: -1, 1: 2}, {5: 2, 10: 3}, 1, 5)[0.1][10] == -1.5
    with pytest.raises(ValueError):
        predict_from_axes({1: 2}, {5: 1}, 1, 5)
