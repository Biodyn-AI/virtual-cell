import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replicate import issue, reliability


def physical():
    rows = []
    for plate, ratio in [("a", 2.0), ("b", 2.0)]:
        for dose, ratio_at_dose in [(0, ratio), (1.0, 1.5), (10.0, 0.8)]:
            rows.append(
                {
                    "site": "test",
                    "plate": plate,
                    "acquisition": plate,
                    "line": "A",
                    "background": "base",
                    "drug": "G",
                    "dose": dose,
                    "well": "w" + str(dose),
                    "count24": 99.0,
                    "count48": 100.0 * ratio_at_dose - 1,
                }
            )
    return pd.DataFrame(rows)


def test_sampling_uncertainty_can_only_attenuate_noisy_rates():
    assert reliability(0.0, 2.0) == 0
    assert reliability(0.5, 0.0) == 1
    assert 0 < reliability(0.5, 1.0) < 1


def test_identical_replicates_give_the_same_peer_rate_and_ignore_other_cell_lines():
    f = physical()
    other = f.copy()
    other["line"] = "B"
    other["count48"] = 900
    out = issue(pd.concat([f, other], ignore_index=True))
    a = out[out.line.eq("A")]
    np.testing.assert_allclose(a["rate"], a["peer_rate"])
    np.testing.assert_allclose(a["control"], 1.0)
    assert (a["repeat_runs"] == 2).all()
    with pytest.raises(ValueError, match="72"):
        issue(f.assign(count72=500))


def test_one_physical_history_has_explicit_fallback():
    f = physical()
    pred = issue(f[f.plate.eq("a")])
    np.testing.assert_allclose(pred["rate"], pred["peer_rate"])
    np.testing.assert_allclose(pred["gate_accelerated"], pred["gate_peer"])
    assert (pred["repeat_runs"] == 1).all()


def test_repeated_technical_wells_within_plate_are_one_physical_run():
    f = physical()
    more = f.assign(well=f.well + "_two")
    out = issue(pd.concat([f, more]))
    assert (out["repeat_runs"] == 2).all()
