import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_replicate_growth_constraint import analyze


def test_independent_repeat_census_collapses_technical_wells_first():
    rows = []
    for acq, late in (("x", 10), ("y", 20)):
        for well in ("w1", "w2"):
            rows.append(
                dict(
                    site="Nyman",
                    cohort="original",
                    plate="p",
                    line="l",
                    drug="d",
                    dose=1,
                    acquisition=acq,
                    well=well,
                    count24=10,
                    count48=20,
                    count72=late,
                )
            )
    out, _ = analyze(pd.DataFrame(rows))
    group = out["Nyman/all"]
    assert group["physical_acquisition_means"]["groups"] == 2
    assert group["all_repeated_acquisitions_below"] == 1
    assert group["nominal_curve_groups"]["below_bound"] == 1
