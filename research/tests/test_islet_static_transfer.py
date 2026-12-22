import math

import pytest

from vhcell.islet_static_transfer import predict_mean_perifusion_insulin_log2


def test_reproduces_original_full_fit_on_public_donor_r228():
    wells = {
        "wells_2p8_to_16p7": [(954.017, 7797.92), (1095.686, 7218.66), (1303.698, 8221.25)],
        "wells_1_to_10": [(3266.536, 3532.54), (1002.436, 17618.46), (958.632, 14799.08)],
        "wells_1_to_16p7": [(2520.314, 7742.55), (1983.717, 8677.33), (3700.711, 7596.42)],
    }
    reference = math.log2(62.8954586784849)
    assert predict_mean_perifusion_insulin_log2(**wells) == pytest.approx(reference, abs=1e-12)
    reverse = {key: values[::-1] for key, values in wells.items()}
    assert predict_mean_perifusion_insulin_log2(**reverse) == pytest.approx(reference, abs=1e-12)


@pytest.mark.parametrize("bad", [[], [(1, 2)] * 2, [(1, 2, 3)] * 3, [(float("inf"), 2)] * 3, [(0, 2)] * 3])
def test_requires_three_positive_paired_wells_per_condition(bad):
    with pytest.raises(ValueError):
        predict_mean_perifusion_insulin_log2(
            wells_2p8_to_16p7=bad, wells_1_to_10=[(1, 2)] * 3, wells_1_to_16p7=[(1, 2)] * 3
        )
