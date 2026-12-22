import numpy as np
import pandas as pd
import pytest
from repeat_replicate_growth_diagnostics import physical_reference


def test_repeated_acquisition_reference_uses_other_plates_and_matched_dose():
    rows = []
    for drug, acq, late in [("A", "p1", 19), ("A", "p2", 39), ("B", "p2", 99)]:
        rows.append(
            {
                "site": "lab",
                "plate": acq,
                "line": "L",
                "drug": drug,
                "dose": 1.0,
                "background": "b",
                "acquisition": acq,
                "well": "B2",
                "count48": 9,
                "count72": late,
            }
        )
    group_forecast = {("lab", r["plate"], "L", r["drug"], 1.0): 1.0 for r in rows}
    summary = physical_reference(pd.DataFrame(rows), group_forecast, "acquisition")
    assert summary["matched_physical_units"] == 2
    assert summary["assay_groups"] == 2
    assert summary["other_consensus_mae"] == pytest.approx(1.0)
    assert summary["nominee_mae"] == pytest.approx(0.5)
    assert summary["all_positive_groups_within_cohort"] == 3


def test_technical_wells_cannot_generate_another_acquisition():
    frame = pd.DataFrame(
        [
            {
                "site": "X",
                "plate": "P",
                "line": "L",
                "drug": "D",
                "dose": 1.0,
                "background": "B",
                "acquisition": "A",
                "well": w,
                "count48": 10,
                "count72": y,
            }
            for w, y in (("X", 12), ("Y", 24))
        ]
    )
    pred = {("X", "P", "L", "D", 1.0): 0.0}
    assert physical_reference(frame, pred, "acquisition")["matched_physical_units"] == 0
    tech = physical_reference(frame, pred, "technical")
    assert tech["matched_physical_units"] == 2
    assert tech["other_consensus_mae"] == pytest.approx(np.log2(25 / 13))
