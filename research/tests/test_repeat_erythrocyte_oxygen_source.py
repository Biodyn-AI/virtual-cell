import zipfile

import pytest
from repeat_erythrocyte_oxygen_source import (
    assign_roles,
    native_cells,
    pressure_37,
    valid_gases,
)


def test_reference_is_physical_ordinal_not_input_order_and_singletons_stay():
    rows = [
        {"id": "person-a/10", "site": "Davis", "person": "a", "ordinal": 10},
        {"id": "person-a/2", "site": "Davis", "person": "a", "ordinal": 2},
        {"id": "person-b/1", "site": "Davis", "person": "b", "ordinal": 1},
        {"id": "person-c/2", "site": "Istanbul", "person": "c", "ordinal": 2},
        {"id": "person-c/3", "site": "Istanbul", "person": "c", "ordinal": 3},
    ]
    roles = assign_roles(rows)
    assert roles == {
        "person-a/10": "person-a/2",
        "person-a/2": "reference",
        "person-b/1": "unpaired",
        "person-c/2": "unpaired",
        "person-c/3": "unpaired",
    }


def test_temperature_reference_and_source_range_exclusions():
    assert pressure_37(80, 37) == 80
    assert pressure_37(80, 33) > 80 > pressure_37(80, 40)
    assert valid_gases(4.5, 40, 7.3)
    assert not valid_gases(80, 4032, 7.3)
    assert not valid_gases(100, 40, 70432)
    assert not valid_gases(float("nan"), 40, 7.3)


def test_reference_duplicates_are_rejected():
    rows = [{"site": "Davis", "person": "a", "ordinal": 1, "id": "a/1"}] * 2
    with pytest.raises(ValueError, match="Duplicate"):
        assign_roles(rows)


def test_held_shared_strings_are_never_resolved_in_reference_projection(tmp_path):
    source = tmp_path / "source.xlsx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<sheet xmlns="urn:sheet"><row><c r="S4" t="s"><v>0</v></c>'
            '<c r="S5" t="s"><v>999</v></c></row></sheet>',
        )
        archive.writestr(
            "xl/sharedStrings.xml", '<sst xmlns="urn:sheet"><si><t>98</t></si></sst>'
        )
    assert native_cells(source, {"S4"}.__contains__) == {"S4": "98"}
    with pytest.raises(KeyError):
        native_cells(source, {"S5"}.__contains__)
