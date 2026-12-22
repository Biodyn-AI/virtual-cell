import numpy as np
import pytest
from repeat_rna_reference_release import ordinary_names, validate


def test_reject_incomplete_or_reordered_receiving_panel():
    names = sorted(ordinary_names("boosted"))
    ids = np.array(["Utrecht/A", "Boston/B"])
    bank = {
        "ids": ids.copy(),
        "names": np.array(names),
        "values": np.zeros((2, len(names))),
    }
    validate(bank, ids, names)
    with pytest.raises(ValueError):
        validate(bank, ids[::-1], names)
    with pytest.raises(ValueError):
        validate(bank, ids, names[:-1])
    bank["values"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate(bank, ids, names)


def test_cardinality_and_unique_field_names():
    tasks = [
        "conventional",
        "boosted",
        "tabdpt",
        "tabicl",
        "kumo_small",
        "kumo_medium",
        "kumo_large",
    ]
    names = [name for kind in tasks for name in ordinary_names(kind)]
    assert len(names) == len(set(names)) == 80
