import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_broad_organoid_cohort import annotate_screens


def test_a_coated_assay_of_a_dome_model_is_excluded_and_reused_conditions_are_checked():
    screens = {
        "s1": dict(
            ScreenID="s1",
            ModelID="m",
            ModelConditionID="c",
            ScreenType="3DO",
            PassesQC="True",
            CanInclude="True",
        ),
        "s2": dict(
            ScreenID="s2",
            ModelID="m",
            ModelConditionID="c2",
            ScreenType="2DO",
            PassesQC="True",
            CanInclude="True",
        ),
    }
    models = {
        "m": dict(
            ModelType="Organoid",
            GrowthPattern="Dome",
            PatientID="p",
            OncotreeLineage="Bowel",
        )
    }
    conditions = {
        "c": dict(ModelID="m", CellFormat="dome"),
        "c2": dict(ModelID="m", CellFormat="adherent"),
    }
    joined = annotate_screens(screens, conditions, models, {"m"}, {"s1", "s2"})
    assert [r["EligibleDome"] for r in joined] == [True, False]
    assert not annotate_screens(screens, conditions, models, set(), {"s1", "s2"})[0][
        "EligibleDome"
    ]
    conditions["c"]["ModelID"] = "different"
    with pytest.raises(ValueError, match="s1"):
        annotate_screens(screens, conditions, models, {"m"}, {"s1", "s2"})
