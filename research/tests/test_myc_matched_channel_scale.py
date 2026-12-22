from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_myc_panel_comparison_removes_only_the_common_shift_in_log_space():
    from review_myc_matched_channel_scale import describe
    # The target and all references have the same four-fold scale shift.
    check = describe(-2., [-2.2, -2., -1.8])
    assert check["raw_MYC_fold"] == .25
    assert check["median_reference_fold"] == .25
    assert check["MYC_per_reference_fold"] == 1.
    with pytest.raises(ValueError):
        describe(-2., [])
