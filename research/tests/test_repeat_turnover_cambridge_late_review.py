import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_cambridge_late_review import allowed_rows, culture_values


def test_unpermitted_abundances_are_never_passed_to_remote_reader():
    source = io.StringIO(
        "Master Protein Descriptions\tAbundance F3 Heavy Sample\n"
        "sp|ABC|F GN=KEEP PE=1\t12\nsp|DEF|G GN=HIDDEN PE=1\tsecret\n"
        "sp|XYZ|H PE=1\tmissing-gene\n"
    )
    projected = allowed_rows(source, {"KEEP"})
    assert "secret" not in projected and "missing-gene" not in projected
    assert "GN=KEEP" in projected


def test_two_distinct_backbones_are_required_in_each_culture():
    values = culture_values(
        [("A", "S", 0.1), ("A", "T", 0.4), ("B", "Y", 0.7)], ["B", "A", "C"]
    )
    np.testing.assert_allclose(values, [np.nan, 0.25, np.nan], equal_nan=True)
    with pytest.raises(ValueError, match="Duplicate"):
        culture_values([("A", "S", 0.1), ("A", "S", 0.4)], ["A"])


def test_registry_provenance_fields_and_other_assays_do_not_become_cultures():
    from repeat_turnover_cambridge_late_review import samples_at_24

    registry = {
        "source_commit": "abc",
        "held_24h_accessed": False,
        "2": {"trt": "untrt", "time": "6", "rep": "1"},
    }
    registry.update(
        {
            n: {"trt": "untrt", "time": "24", "rep": str(j)}
            for j, n in enumerate(("3", "9", "15"), 1)
        }
    )
    assert samples_at_24(registry, "untrt") == [(1, "3"), (2, "9"), (3, "15")]
    registry["16"] = registry["15"]
    with pytest.raises(ValueError, match="three distinct"):
        samples_at_24(registry, "untrt")
