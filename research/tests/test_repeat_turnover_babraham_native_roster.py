import numpy as np
import pytest
from repeat_turnover_babraham_native_roster import native_panel


def test_a_single_backbone_can_never_create_a_second_physical_observation():
    a = {
        "genes": {"G": 0.4},
        "peptide_ratios": [
            ["G", "PEPK", 0.3],
            ["G", "PEPR", 0.5],
            ["ONE", "ONLYR", 0.6],
        ],
    }
    b = {
        "genes": {"T": 0.7},
        "peptide_ratios": [
            ["G", "PEPK", 0.2],
            ["T", "MOREK", 0.6],
            ["T", "MORER", 0.8],
        ],
    }
    c = {"genes": {}, "peptide_ratios": []}
    panel, peptides = native_panel({"A": a, "B": b, "C": c}, {"G"}, {"T"})
    assert panel["ids"].tolist() == ["G", "T"]
    np.testing.assert_equal(
        panel["early"], [[0.4, np.nan, np.nan], [np.nan, 0.7, np.nan]]
    )
    assert list(zip(peptides["gene"], peptides["rep"])) == [
        ("G", "A"),
        ("G", "A"),
        ("T", "B"),
        ("T", "B"),
    ]
    with pytest.raises(ValueError):
        native_panel({"A": a | {"genes": {"G": 0.9}}, "B": b, "C": c}, set(), set())


def test_shared_roster_requires_the_same_physical_culture_and_canonical_query_gene():
    from repeat_turnover_babraham_native_roster import shared_physical

    native = {
        "ids": np.array(["A", "B", "C", "D"]),
        "anchor": np.array([False, False, True, False]),
        "physical": np.array(["A", "B", "C"]),
        "early": np.array(
            [
                [0.1, 0.2, np.nan],
                [0.4, np.nan, np.nan],
                [0.7, 0.3, 0.2],
                [0.4, np.nan, np.nan],
            ]
        ),
    }
    group = {
        "ids": np.array(["B", "D", "C", "A"]),
        "anchor": np.array([False, False, True, False]),
        "physical": np.array(["C", "A", "B"]),
        "early": np.array(
            [
                [np.nan, np.nan, 0.2],
                [np.nan, 0.5, np.nan],
                [0.4, 0.4, 0.4],
                [np.nan, 0.8, np.nan],
            ]
        ),
    }
    ids, mask = shared_physical([native, group], "early")
    assert ids.tolist() == ["A", "D"]
    np.testing.assert_equal(mask, [[True, False, False], [True, False, False]])
    with pytest.raises(ValueError):
        shared_physical(
            [native, group | {"anchor": np.array([False, True, True, False])}], "early"
        )
