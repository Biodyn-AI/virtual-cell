import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_replicate_growth_phenopop import physical_curves, count_mean


def test_acquisition_specific_controls_keep_donors_and_well_weights():
    rows = []
    for run, n in (("r1", 1), ("r2", 2)):
        for well, drug, dose, arm, a, b in [
            ("c", "vehicle", 0, "control", 10 * n, 20 * n),
            ("d", "D", 1, "single", 30 * n, 40 * n),
        ]:
            rows.append(
                dict(
                    site="s",
                    cohort="c",
                    background="b",
                    plate="p",
                    line="l",
                    acquisition=run,
                    well=well,
                    drug=drug,
                    dose=dose,
                    arm=arm,
                    count24=a,
                    count48=b,
                )
            )
    curves = list(physical_curves(pd.DataFrame(rows)))
    assert len(curves) == 2
    assert [c["count48"][0] for c in curves] == [20, 40]
    np.testing.assert_allclose(
        count_mean([0.0, 1.0], [39.0, 79.0], [1, 2]),
        np.log2((40 + 2 * 160) / (40 + 2 * 80)),
    )
    assert np.isnan(count_mean([0.0, np.nan], [39.0, 79.0], [1, 2]))
