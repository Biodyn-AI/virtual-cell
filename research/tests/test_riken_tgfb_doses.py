from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_gate_subtracts_control_before_integrating_and_caps_the_reference():
    from forecast_riken_tgfb_doses import dose_gates
    curves = {0:[1,2,1], 12.5:[0,3,0], 200:[1,4,1], 800:[1,6,1]}
    assert dose_gates(curves, 1) == {0:0.,12.5:.5,200:1.,800:1.}
    with pytest.raises(ValueError):
        dose_gates({0:[2,2], 200:[1,2]}, 1)


def test_dose_labels_match_cells_by_barcode_and_check_physical_tag():
    from challenge_riken_tgfb_doses import tag_columns
    rows = [{"Sample":"c-1","GBC_annot":"GBC2","Values":"2"},
            {"Sample":"a-1","GBC_annot":"GBC1","Values":"1"}]
    assert tag_columns(["a-1","b-1","c-1"],rows) == {0:[0],12.5:[2]}
    with pytest.raises(ValueError):
        tag_columns(["a-1"],[{**rows[1],"Values":"2"}])
    with pytest.raises(ValueError):
        tag_columns(["a-1"],[rows[1],rows[1]])


def test_contrasts_check_each_raw_count_and_subtract_the_lower_dose_forecast():
    from challenge_riken_tgfb_doses import contrast
    raw = np.array([[10,40,80],[18,15,6]])
    forecasts = {"0":{"A":0,"B":0},"25":{"A":2,"B":0},"50":{"A":3,"B":0}}
    point = contrast(raw,raw,[0,25,50],["A","B"],forecasts,{"A":2,"B":0},25,50)
    assert set(point) == {"A"}
    assert point["A"]["gated"] == 1
    assert point["A"]["ungated"] == 0
    assert point["A"]["observed"] == pytest.approx(np.log2(80.5/40.5))
