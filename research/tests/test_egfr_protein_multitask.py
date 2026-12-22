import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from egfr_protein_multitask import score_site


def test_one_receiver_reference_transfers_signed_dose_pattern():
    observations = {"R1": {0.03: .5, .3: .6, 3: 1, 10: 1.3},
                    "R2": {0.03: -.5, .3: -.4, 3: 0, 10: .3}}
    out = score_site(observations)
    assert out["R1_to_R2"]["MAE"]["anchored_offset"] < 1e-12
    assert out["R1_to_R2"]["MAE"]["donor"] == 1
    observations["R2"][.03] = -15
    changed = score_site(observations)
    assert out["R1_to_R2"]["rows"][0]["predictions"] == changed["R1_to_R2"]["rows"][0]["predictions"]


def test_missing_shared_positive_reference_prevents_transfer():
    assert score_site({"R1": {.03: 1}, "R2": {.03: 2}}) == {}


def test_capped_response_uses_linear_fold_excess_and_remains_defined_for_repression():
    import math
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
    from vhcell.protein_response_surface import capped_dose_response
    assert capped_dose_response([0, .5, 1, 2], 1, 1) == {0: 0, .5: math.log2(1.5), 1: 1, 2: 1}
    assert math.isclose(capped_dose_response([.5], 1, -1)[.5], math.log2(.75))
