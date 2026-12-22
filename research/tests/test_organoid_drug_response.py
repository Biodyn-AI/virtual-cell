from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from organoid_drug_response import simultaneous, early_forecast


def test_bliss_null_model_and_purely_source_calibrated_zero_interaction():
    source = np.array([[0.9, 0.7, 0.5], [0.6, 0.4, 0.3], [0.8, 0.5, 0.4]])
    donor = source[:1] * source[1:]
    hold = np.array([[[0.95, 0.8, 0.6], [0.7, 0.5, 0.4], [0.85, 0.45, 0.2]]])
    p = simultaneous(source, donor, hold)
    np.testing.assert_allclose(p["partial_interaction"], hold[:, :1] * hold[:, 1:])
    np.testing.assert_allclose(
        p["highest_single_agent"], np.minimum(hold[:, :1], hold[:, 1:])
    )


def test_unchanged_early_signal_never_generates_a_personal_slope():
    source = np.array([[1, 0.8, 0.7, 0.6], [0.9, 0.4, 0.3, 0.2]])
    early = np.array([[[1.0, 1.0], [0.9, 0.9]]])
    p = early_forecast(source, early)
    np.testing.assert_allclose(
        p["source_persistence"], np.broadcast_to(early[:, :, 1:], (1, 2, 2))
    )


def test_technical_reference_uses_other_wells_and_separate_vehicle_medians():
    from organoid_drug_response import well_reference

    obs, reference = well_reference(
        np.array([2.0, 8.0, 12.0, np.nan, np.nan, np.nan]),
        np.array([4.0, 4.0, 8.0, np.nan, np.nan, np.nan]),
    )
    np.testing.assert_allclose(obs, [0.5, 2.0, 1.5])
    np.testing.assert_allclose(reference, [10 / 6, 7 / 6, 5 / 4])


def test_scalar_raw_reader_handles_xlsx_column_pairs():
    from verify_organoid_drug_response import xlsx_column

    assert [xlsx_column(i) for i in [1, 26, 27, 32, 37]] == ["A", "Z", "AA", "AF", "AK"]
