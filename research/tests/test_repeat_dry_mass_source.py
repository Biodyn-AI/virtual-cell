import csv
from io import StringIO

import pytest
from repeat_dry_mass_source import assign_roles, project_native, york_projection


def test_native_selection_uses_original_frames_only():
    clocks = {7: 100, 12: 102, 17: 105, 22: 109, 27: 110, 47: 120}
    assert project_native(clocks, 7) == [100, 102, 105, 109, 110]
    assert project_native({k: v for k, v in clocks.items() if k != 17}, 7) is None
    assert project_native({**clocks, 17: 0}, 7) is None


def test_dates_shared_across_treatments_and_lines_cannot_cross_roles():
    records = [
        {"line": "a", "date": "2020-04-04"},
        {"line": "a", "date": "2020-05-01"},
        {"line": "b", "date": "2020-05-01"},
        {"line": "a", "date": "2020-06-02"},
    ]
    assert assign_roles(records) == {"2020-04-04", "2020-05-01"}


def test_held_mass_and_duration_never_enter_enrolment():
    # A refused conversion sentinel at four hours must pass early processing.
    def tables(future):
        fields = ["Frame", "Tracking ID", "Lineage ID", "Dry Mass (pg)"]
        rows = [fields] + [
            [2 + n, "1", "4", x]
            for n, x in zip((0, 5, 10, 15, 20, 40), [100] * 5 + [future])
        ]
        return list(
            csv.DictReader(StringIO("\n".join(",".join(map(str, row)) for row in rows)))
        )

    early, outcome = york_projection(tables("REDACTED"), release=False)
    assert early == {"1": ("4", 2, [100] * 5)} and outcome == {}
    early2, outcome2 = york_projection(tables(122), release=True)
    assert early2 == early and outcome2 == {"1": 122}
    assert york_projection(tables(122)[:-1], release=False)[0] == early


def test_duplicate_early_frame_cannot_be_chosen():
    metadata = {"Tracking ID": "7", "Lineage ID": "6", "Dry Mass (pg)": "2"}
    rows = [dict(metadata, Frame=str(k)) for k in (1, 6, 11, 11, 16, 21)]
    with pytest.raises(ValueError, match="Duplicate"):
        york_projection(rows, release=False)


def test_design_reads_only_annotated_concentration_and_shared_id():
    from repeat_dry_mass_york_design import concentration

    assert concentration("Control", None) == 0
    assert concentration("Untreated", 30) == 0
    assert concentration("1nM", None) == 0.001
    assert concentration("1µM", None) == 1
    assert concentration("Treated", 30) == 30
    with pytest.raises(ValueError):
        concentration("Treated", None)
