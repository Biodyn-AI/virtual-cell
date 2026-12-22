import openpyxl
from repeat_erythrocyte_newyork_source import extract


def test_week_three_can_be_malformed_without_affecting_the_early_view(tmp_path):
    sheet = openpyxl.Workbook()
    tab = sheet.active
    tab.title = "Summary"
    for i, label in enumerate(
        [
            "Unit",
            "Vol 9 - Pre Sup",
            "Vol 9 - 1 Week Sup",
            "Vol 9 - 2 Week Sup",
            "Vol 9 - 3 Week Sup",
            "Vol 27 - 1 Week Sup",
            "Vol 27 - 2 Week Sup",
        ],
        2,
    ):
        tab.cell(2, i, label)
    for row, name in [(5, "D-Glucose"), (7, "Lactate")]:
        tab.cell(row, 1, name)
        tab.cell(row, 2, "uM")
        for col, val in [
            (3, "untreated baseline omitted"),
            (4, 2000),
            (5, 3000),
            (6, "masked - do not parse"),
            (7, 5000),
            (8, 6000),
        ]:
            tab.cell(row, col, val)
    path = tmp_path / "native.xlsx"
    sheet.save(path)
    early = extract(path, (1, 2))
    assert early["9"][1]["glucose"] == 2.0
    assert early["27"][2]["lactate"] == 6.0


def test_missing_later_clock_remains_in_preissued_roster(tmp_path):
    sheet = openpyxl.Workbook()
    tab = sheet.active
    tab.title = "Summary"
    tab.cell(2, 3, "Vol 9 - 1 Week Sup")
    tab.cell(2, 4, "Vol 9 - 2 Week Sup")
    for row, name in [(5, "D-Glucose"), (7, "Lactate")]:
        tab.cell(row, 1, name)
        tab.cell(row, 2, "uM")
        tab.cell(row, 3, 2000)
        tab.cell(row, 4, 3000)
    p = tmp_path / "native.xlsx"
    sheet.save(p)
    assert extract(p, (3,))["9"] == {}


def test_duplicate_early_label_preserves_original_unit_as_unresolved(tmp_path):
    book = openpyxl.Workbook()
    tab = book.active
    tab.title = "Summary"
    for i, label in enumerate(
        [
            "Vol 39 - 1 Week Sup",
            "Vol 39 - 1 Week Sup",
            "Vol 39 - 2 Week Sup",
            "Vol 39 - 3 Week Sup",
        ],
        3,
    ):
        tab.cell(2, i, label)
    for r, n in [(5, "D-Glucose"), (7, "Lactate")]:
        tab.cell(r, 1, n)
        tab.cell(r, 2, "uM")
        for c in range(3, 7):
            tab.cell(r, c, c * 1000)
    p = tmp_path / "duplicate.xlsx"
    book.save(p)
    assert 1 not in extract(p, (1, 2))["39"]
    assert extract(p, (3,))["39"][3]["glucose"] == 6.0
