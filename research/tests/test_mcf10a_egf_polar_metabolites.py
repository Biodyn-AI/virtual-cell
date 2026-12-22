from pathlib import Path
import runpy

import pytest


contrast = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                              "scripts/mcf10a_egf_polar_metabolites.py"))["contrasts"]


def test_biological_runs_use_own_vehicle_and_equal_log_weights():
    values = [[1]*3+[2]*3+[4]*3, [8]*3+[4]*3+[16]*3]
    ratios, geometric = contrast(values)
    assert ratios == [[2, 4], [.5, 2]]
    assert geometric == pytest.approx([1, 8**.5])


def test_missing_control_is_unscorable():
    with pytest.raises(ValueError):
        contrast([[0]*3+[1]*6, [1]*9])
