from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_replicated_well_reference_excludes_own_and_other_sample_measurements():
    from repeat_fibroblast_respiration_domain import replicate_reference

    wells = pd.DataFrame(
        {
            "plate": ["a", "a", "a", "a"],
            "culture": ["x", "x", "x", "y"],
            "donor": ["c"] * 4,
            "well": ["A03", "A01", "A02", "A04"],
        }
    )
    observed = np.array([3.0, 1.0, 2.0, 9.0])
    reference = replicate_reference(wells, observed)
    np.testing.assert_equal(reference, [1.0, 2.0, 3.0, np.nan])


def test_six_native_calibration_cycles_recover_a_known_log_phase_ratio():
    from repeat_fibroblast_respiration_domain import calibration_table

    pre = np.array([[30.0, 36.0, 25.0], [75.0, 87.0, 66.0]])
    frame = pd.DataFrame(
        {
            "well_id": ["a", "b"],
            "plate": ["p", "p"],
            "well": ["A02", "B02"],
            "culture": ["c", "c"],
            "donor": ["d", "d"],
            "condition": ["s", "s"],
            "role": ["calibration", "calibration"],
        }
    )
    cal = pd.DataFrame({"well_id": ["b", "a"], "response": [30.0, 12.0]})
    for j in range(3):
        frame["basal" + str(j)] = pre[:, j]
        cal["cycle" + str(j)] = pre[::-1, j] * 0.4
    long, ratios = calibration_table(frame, cal)
    assert len(long) == 12 and len(ratios) == 2
    np.testing.assert_allclose(ratios.log_ratio, np.log(0.4))
