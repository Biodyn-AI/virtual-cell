from repeat_dry_mass_position_replay import physical_matches


def test_reciprocal_trace_ignores_changed_cell_names_and_detects_tie():
    def row(frame, identifier, x, mass):
        return {
            "Frame": str(frame),
            "Tracking ID": identifier,
            "Pixel Position X (Pixels)": str(x),
            "Pixel Position Y (pixels)": "0",
            "Dry Mass (pg)": str(mass),
        }

    rows = [
        row(3, "a", 0, 10),
        row(3, "b", 20, 10),
        row(4, "a", 1, 2),
        row(4, "b", 19, 50),
        row(5, "new", 2, 4),
        row(5, "a", 30, 10),
        row(5, "b", 18, 90),
    ]
    assert physical_matches(rows, {"a": 3, "b": 3}, steps=2) == {
        "a": [4.0, 0],
        "b": [90.0, 1],
    }
    rows.append(row(4, "tie", -1, 7))
    assert physical_matches(rows, {"a": 3}, steps=2) == {"a": [None, None]}
