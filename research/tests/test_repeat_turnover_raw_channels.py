import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_raw_channels import read_channels


def test_old_channel_can_be_observed_when_new_is_undetectable_and_pair_stays_missing():
    p = [(2, 500.0, 504.0, 30.0, "G", "SEQ")]
    mz = np.array([499, 500, 500.50168, 503, 504, 504.50168])
    high = np.array([500, 12000, 5000, 300, 200, 100])
    scans = [(27, mz, high), (29, mz, high), (31, mz, high), (80, mz, high)]
    measured = read_channels(p, scans, old_is_heavy=False)
    assert measured["G"]["old_peptides"] == 1 and measured["G"]["new_peptides"] == 0
    assert (
        measured["G"]["old_intensity"] == 17000
        and measured["G"]["new_intensity"] is None
    )
    assert measured["G"]["searched_peptides"] == 1
