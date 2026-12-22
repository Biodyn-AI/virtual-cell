import numpy as np
from repeat_mass_continuation_source import Field, window


def synthetic(split=False):
    frame = np.repeat(np.arange(121), 2)
    hours = frame / 10
    ids = np.tile([1, 2], 121)
    if split:
        ids[(frame > 80) & (ids == 1)] = 3
    x = np.tile([1.0, 25.0], 121)
    xy = np.c_[x, np.zeros(len(x))]
    mass = (100 + frame).astype(float)
    return Field(frame, hours, ids, xy, xy, mass, np.full(len(frame), 200.0))


def test_early_features_and_enrollment_are_unchanged_when_the_later_identity_and_mass_change():
    a = synthetic()
    b = synthetic(True)
    b.mass[b.frame > 80] = np.nan
    cell = {
        "track_id": "x",
        "site": "York",
        "native_id": "1",
        "origin_frame": "0",
        "origin_hours": "0",
        "drug": "dox",
        "dose_uM": "1",
        "date": "2019",
        "well": "A1",
        "field": "z",
    }
    a1 = window(a, cell, 8, False)
    b1 = window(b, cell, 8, False)
    assert a1 == b1 and a1["mass4"] == 180 and "original" not in a1
    assert (
        window(a, cell, 8, True)["original"] == 1
        and window(b, cell, 8, True)["original"] == 0
    )


def test_position_only_and_original_id_are_distinct_receiving_targets():
    physical = synthetic(True)
    cell = {
        "track_id": "x",
        "site": "York",
        "native_id": "1",
        "origin_frame": "0",
        "origin_hours": "0",
        "drug": "dox",
        "dose_uM": "1",
        "date": "2019",
        "well": "A1",
        "field": "z",
    }
    labels = window(physical, cell, 8, True)
    assert (
        labels["original"] == 0
        and labels["position"] == 1
        and labels["field_imaged"] == 1
    )
    assert labels["same_detection"] is None


def test_incomplete_early_history_is_preserved_in_the_risk_set():
    field = synthetic()
    field.mass[(field.frame == 70) & (field.ids == 1)] = np.nan
    cell = {
        "track_id": "x",
        "site": "York",
        "native_id": "1",
        "origin_frame": "0",
        "origin_hours": "0",
        "drug": "dox",
        "dose_uM": "1",
        "date": "2019",
        "well": "A1",
        "field": "z",
    }
    out = window(field, cell, 8, False)
    assert out["mass2"] is None and out["mass4"] == 180
