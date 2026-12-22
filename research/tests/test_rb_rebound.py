import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_rebound_model import expand, activation, transfer, calibrated_changes


def test_residual_cells_expand_without_spontaneous_creation():
    assert expand([0., .5, 1.], 2.) == pytest.approx([0., 2/3, 1.])
    assert expand([.2, .5], 1.) == pytest.approx([.2, .5])
    with pytest.raises(ValueError):
        expand([1.1], 2.)


def test_one_calibrator_and_one_way_recruitment():
    early = np.array([.3, .4, .5])
    late = early + .4*(.8-early)
    assert activation(early, late, .8) == pytest.approx(.4)
    assert transfer(early, .8, .4) == pytest.approx(late)
    held = calibrated_changes(early, late, .8, 1)
    other = calibrated_changes(early, [0.,late[1],1.], .8, 1)
    assert held == other


def test_frozen_sister_drug_forecast_ignores_held_palbo_48h_values():
    from rb_rebound_challenge import mcf7
    from lineage_clock import load
    from rb_rebound_figures import DOSES, DRUGS

    figure = {}
    for drug in DRUGS:
        for hour in (24,48):
            for phase in ("G1","G2"):
                figure[f"{drug}_{hour}_{phase}"] = {
                    str(d): {"3":{"positive_fraction":.8/(1+d)}} for d in DOSES
                }
    fit = load(Path(__file__).resolve().parents[1] / "results/rb_response_frozen.json.gz")
    first = mcf7(figure, fit)["Palbociclib_G1"]
    for d in DOSES:
        if d:
            figure["Palbociclib_48_G1"][str(d)]["3"]["positive_fraction"] = .9
    after = mcf7(figure, fit)["Palbociclib_G1"]
    assert first["methods"] == after["methods"]
    assert first["mae"] != after["mae"]


def test_background_correction_in_both_band_intensity_scales():
    from rb_rebound_figures import printed_band

    panel = np.full((64, 40), 200.)
    panel[20:40, 5:35] = 100.
    for optical in (False,True):
        assert printed_band(panel,20,0,60,8,optical) > 0
        assert printed_band(np.full_like(panel,200),20,0,60,8,optical) == 0
