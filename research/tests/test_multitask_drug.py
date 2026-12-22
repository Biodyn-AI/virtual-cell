import numpy as np
import pandas as pd

from scripts import multitask_drug as drug


def test_paired_model_joins_drop_ambiguous_names_and_duplicate_patients():
    meta = pd.DataFrame(
        [
            ("ACH-2", "P", "AB", "AB", "SIDM2", "lung"),
            ("ACH-1", "P", "AC", "AC", "SIDM1", "lung"),
            ("ACH-3", "Q", "A-B", "AB", "SIDM3", "lung"),
            ("ACH-4", "R", "CD", "CD", "SIDM4", "skin"),
        ],
        columns=[
            "ModelID",
            "PatientID",
            "CellLineName",
            "StrippedCellLineName",
            "SangerModelID",
            "OncotreeLineage",
        ],
    )
    broad = pd.DataFrame(
        {
            "index_ccl": [10, 11, 12],
            "ccl_name": ["AB", "AC", "CD"],
            "snp_fp_status": ["SNP-matched-reference"] * 3,
        }
    )
    joined = drug.match_donors(meta, broad, set(meta.SangerModelID))
    assert joined.ModelID.tolist() == ["ACH-1", "ACH-4"]


def test_landmarks_drop_duplicate_drug_profiles_and_follow_history():
    rng = np.random.default_rng(42)
    pilots = rng.normal(size=(80, 5))
    pilots[:, 1] = pilots[:, 0]
    panel = drug.select_pilots(pilots, np.arange(5), 3)
    assert len(panel) == 3 and len(set(panel).intersection({0, 1})) <= 1
    assert np.array_equal(panel, drug.select_pilots(pilots.copy(), np.arange(5), 3))


def test_stacker_minimizes_absolute_error_and_ignores_missing():
    y = np.array([[0.2, 0.3], [0.2, np.nan], [0.2, 0.3]])
    models = np.array([np.zeros((3, 2)), np.ones((3, 2))])
    weights = drug.blend_weights(models, y)
    assert np.isclose(weights.sum(), 1)
    assert np.all(weights >= 0)
    assert np.isclose(weights[1], 0.2, atol=2e-5)


def test_same_drug_connectivity_block_excluded_across_salt_or_stereo_names():
    table = pd.DataFrame(
        [
            {
                "inchikey": "ABCDEFGHIJKLMN-Q",
                "xinchikey": "QWERTYUIOPASDF-W",
                "ctrp2_master_cpd_id": "9",
                "gdsc_drugid": "",
            },
            {
                "inchikey": "QWERTYUIOPASDF-E",
                "xinchikey": "",
                "ctrp2_master_cpd_id": "",
                "gdsc_drugid": "55",
            },
            {
                "inchikey": "ZXCVBNMASDFGHJ-Q",
                "xinchikey": "",
                "ctrp2_master_cpd_id": "8",
                "gdsc_drugid": "",
            },
        ]
    ).fillna("")
    pilots, outputs = drug.disjoint_chemistry(table, {55})
    assert pilots == {8: "ZXCVBNMASDFGHJ"} and outputs == {55: "QWERTYUIOPASDF"}


def test_logit_bias_correction_is_bounded_and_shrinks_with_small_history():
    forecast = np.full((4, 2), 0.5)
    outcomes = np.broadcast_to([0.6, 0.2], (4, 2)).copy()
    offsets = drug.historical_logit_offset(outcomes, forecast)
    adjusted = drug.correct_offset(forecast, offsets)
    assert np.all((adjusted[:, 0] > 0.5) & (adjusted[:, 0] < 0.6))
    assert np.all((adjusted[:, 1] < 0.5) & (adjusted[:, 1] > 0.2))
