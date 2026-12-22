from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_tgfb_myc_repression import repression_gain


def test_promoter_repression_is_monotone_and_preserves_unexposed_state():
    basis = np.array([[.1, .4], [.3, .65]])
    assert repression_gain(basis, np.log2(1 - .47*basis)) == pytest.approx(-.47)
    assert repression_gain(basis, np.log2(1 + .5*basis)) == 0
    with pytest.raises(ValueError):
        repression_gain(np.full_like(basis, 1.5), np.zeros_like(basis))


def test_opt_in_adds_exactly_one_independently_calibrated_birth():
    from simulate_mcf10a_tgfb_response import transcription_roster
    roster={"ATR":{"gain":-.5}}
    assert transcription_roster(roster,"direct",False)==roster
    for variant in ("direct","delayed"):
        expanded=transcription_roster(roster,variant,True)
        assert expanded["ATR"]==roster["ATR"]
        assert -.95 <= expanded["MYC"]["gain"] <= 0
        assert set(expanded)=={"MYC","ATR"} and set(roster)=={"ATR"}


def test_previously_unseen_freiburg_myc_uses_each_physical_block_control():
    from score_tgfb_myc_transcription import paired_freiburg
    samples=[{"block":1,"minute":0},{"block":2,"minute":0},
             {"block":1,"minute":180},{"block":2,"minute":180},{"block":1,"minute":2880}]
    observed=paired_freiburg(samples,[10.,30.,20.,15.,0.],[1.]*5)
    assert observed[180] == pytest.approx([np.log2(20.5/10.5),np.log2(15.5/30.5)])
    assert 2880 not in observed
