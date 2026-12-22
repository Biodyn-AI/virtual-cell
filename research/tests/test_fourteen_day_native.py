from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_registered_fourteen_day_clock_preserves_each_previous_sampling_time():
    from simulate_tgfb_six_day_native import CLOCKS, simulation_clocks
    assert simulation_clocks(6) == CLOCKS
    assert simulation_clocks(8) == CLOCKS + [10080,11520]
    assert simulation_clocks(14) == CLOCKS + list(range(7*1440,15*1440,1440))
    with pytest.raises(ValueError):
        simulation_clocks(7)


def test_only_certified_nonzero_riken_doses_enter_the_native_cell():
    from simulate_tgfb_six_day_native import riken_exposure
    assert riken_exposure(12.5) == pytest.approx(.470739676323)
    assert riken_exposure(800.) == riken_exposure(200.)
    for outside in (0, -1, 99, float("nan")):
        with pytest.raises(ValueError):
            riken_exposure(outside)
