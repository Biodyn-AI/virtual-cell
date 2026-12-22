import pytest

from scripts.paper_inventory import audit_tables, versions


def test_source_rows_and_untabulated_numeric_lines_are_checked():
    table = [["", 1, ["ID", "Score"], [["A", "2"]]]]
    assert audit_tables("|ID|Score|\n|---|---|\n|A|2|", table) == 1
    for bad in ["|ID|Score|\n|---|---|\n|A|4|", "|ID|Score|\n|---|---|\n|A|2|\n|B|5|"]:
        with pytest.raises(ValueError):
            audit_tables(bad, table)


def test_versions_retain_edits_and_removals_in_order():
    changes = "!cccc\n:100644 000000 1234 0000 D\told\n!bbbb\n:100644 100644 1111 1234 M\told\n!aaaa\n:000000 100644 0000 1111 A\told\n"
    assert versions(changes)["old"] == [
        ["cccc", None],
        ["bbbb", "1234"],
        ["aaaa", "1111"],
    ]
