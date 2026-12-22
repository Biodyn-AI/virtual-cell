import pytest

from repeat_three_clock_confluence import measured


def test_each_label_uses_its_own_clock_and_rejects_mismatched_metric():
    rows = [
        ["Vessel Name: recipient"], ["Metric: U2OS Confluence (%)"],
        ["Date Time", "Elapsed", "agent (A2)", "Date Time", "Elapsed", "DMSO (A1)"],
        [None, 48, 91, None, 0, 10.1], [None, 50, 93, None, 12, 12.5],
        [None, 52, 95, None, 24, 21.3], [None, 54, 97, None, 36, 24.7],
    ]
    assert measured(rows, "recipient", "DMSO (A1)") == [10.1, 12.5, 21.3, 24.7]
    assert measured([[".Vessel Name: recipient"], *rows[1:]], "recipient", "DMSO (A1)") == [10.1, 12.5, 21.3, 24.7]
    assert measured([["Metric: Confluence standard deviation (%)"], *rows[2:]], "recipient", "DMSO (A1)") is None
    with pytest.raises(ValueError, match="Repeated"):
        measured(rows + [rows[-1]], "recipient", "DMSO (A1)")
