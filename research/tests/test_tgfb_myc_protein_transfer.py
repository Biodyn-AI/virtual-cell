from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_physical_contrasts_use_the_paired_arm_and_correct_clock():
    from score_tgfb_myc_protein_transfer import stock_fold

    run = {"minutes": [0, 60, 1440], "arms": {
        "treated": {"protein_nmol": {"MYC": [4, 5, 6]}},
        "control": {"protein_nmol": {"MYC": [4, 2, 8]}},
    }}
    assert stock_fold(run, "treated", "control", 1440) == .75
    assert stock_fold(run, "treated", "treated", 1440, own_initial=True) == 1.5
    with pytest.raises(ValueError):
        stock_fold(run, "treated", "control", 1500)


def test_background_corrected_loading_removes_lane_loading_and_linear_illumination():
    from score_tgfb_myc_protein_transfer import lane_integrals

    image = np.repeat((100. + 2 * np.arange(20))[:, None], 20, axis=1)
    image[6:10, 1:6] -= 10
    image[6:10, 11:16] -= 20
    signal = lane_integrals(image, [3, 13], 2, (5, 11), ((2, 5), (11, 14)))
    assert signal == pytest.approx([200., 400.])
