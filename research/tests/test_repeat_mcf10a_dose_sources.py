from repeat_mcf10a_dose_sources import dose_is_held, masked_projection


def test_alternate_interior_keeps_both_endpoints_and_hides_late_values():
    assert [dose_is_held(i, 6) for i in range(6)] == [
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    stored = {
        "GRvalue": "forbidden",
        "cell_count": "forbidden",
        "cell_count__time0": "20",
        "cell_count__ctrl": "40",
    }
    assert masked_projection(stored, True) == {"time0": 20.0, "control": 40.0}


def test_forecast_validation_rejects_missing_rows_and_missing_counts():
    import numpy as np
    import pytest
    from repeat_mcf10a_dose_sources import validate_forecasts

    issued = {
        "source_row": np.array([4, 8]),
        "names": np.array(["model", "anchor"]),
        "values": np.ones((2, 2)),
        "counts": np.ones((2, 2)),
    }
    validate_forecasts(issued, {4, 8}, "model")
    with pytest.raises(ValueError, match="roster"):
        validate_forecasts(issued, {4, 8, 11}, "model")
    issued["counts"][0, 0] = np.nan
    with pytest.raises(ValueError, match="count"):
        validate_forecasts(issued, {4, 8}, "model")
