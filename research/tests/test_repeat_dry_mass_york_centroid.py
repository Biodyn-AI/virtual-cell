from repeat_dry_mass_york_centroid import relink


def detection(frame, track, x, mass="UNREAD"):
    return {
        "Frame": str(frame),
        "Tracking ID": track,
        "Pixel Position X (pixels)": str(x),
        "Pixel Position Y (pixels)": "0",
        "Dry Mass (pg)": str(mass),
    }


def test_swap_preserves_geometry_and_uses_no_intermediate_masses():
    rows = [
        detection(1, "a", 5),
        detection(1, "b", 15),
        detection(2, "a", 5),
        detection(2, "b", 15),
        detection(3, "a", 15, 210),
        detection(3, "b", 5, 101),
    ]
    assert relink(rows, {"a": 1, "b": 1}, 2) == {"a": (101.0, 0), "b": (210.0, 0)}


def test_blank_native_id_can_supply_endpoint_and_ambiguous_pairs_are_left_missing():
    assert relink([detection(1, "a", 0), detection(2, "", 1, 102)], {"a": 1}, 1) == {
        "a": (102.0, None)
    }
    assert relink(
        [detection(1, "a", 2), detection(2, "b", 1), detection(2, "c", 3)], {"a": 1}, 1
    ) == {"a": (None, None)}
    assert relink([detection(1, "a", 2), detection(3, "a", 2)], {"a": 1}, 2) == {
        "a": (None, None)
    }


def test_original_case_variant_in_york_pixel_header():
    start = detection(1, "a", 2)
    target = detection(2, "a", 2, 114)
    for row in [start, target]:
        row["Pixel Position X (Pixels)"] = row.pop("Pixel Position X (pixels)")
    assert relink([start, target], {"a": 1}, 1) == {"a": (114.0, 1)}
