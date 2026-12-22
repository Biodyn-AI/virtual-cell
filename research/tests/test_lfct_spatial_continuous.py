import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_motion_uses_only_prior_one_to_one_links_and_resets_at_birth():
    from lfct_spatial_continuous import geometry
    view = {"width":100,"height":80,"counts":[1,1,2], "spots":[
        [0,1,15,35],[1,2,8,35],[2,3,7,35],[2,4,10,35]], "edges":[[1,2],[2,3],[2,4]]}
    geo = geometry(view)
    assert geo["bin"].tolist() == [2,1]
    assert geo["motion"].tolist() == pytest.approx([0,np.tanh(7/5)])
    assert geo["movement"][2,1] == 1
    assert geo["daughters"][1,1] == 1
    assert geo["daughters"][1,2] == 1
    assert sorted(geo["present"]) == [(1,1,0),(2,1,0)]


def test_smoothed_distance_loss_and_calibrated_division_are_valid_probabilities():
    from lfct_spatial_continuous import fitted_probs
    model={"division":[-3.0,.5], "ending":[-1.2,-2.], "ending_motion":[-1.2,-2.,1.],
           "constant_div":.01,"constant_end":.03}
    dist=np.array([2.,20.,70.])
    known=np.zeros(3,int)
    age=np.ones(3,int)
    div,end=fitted_probs(model,"edge_stage",dist,np.zeros(3),known,age)
    assert np.all(div>0) and np.all(div+end<1)
    assert np.all(np.diff(end)<0)


def test_public_cell_forecast_matches_its_fold_coefficients_and_sums_to_one():
    from lfct_spatial_predict import predict_cell
    values = {"division":[-3.0,.5], "ending":[-1.2,-2.],"ending_motion":[-1.2,-2.,1.],
              "constant_div":.01,"constant_end":.03}
    report = {"fields":{"F":{"fine":values}}}
    edge = predict_cell(report, .25, False, 2., 5., "F")
    core = predict_cell(report, .25, False, 70., 0., "F")
    assert edge["unresolved_ending"] > core["unresolved_ending"]
    assert edge["division"] == core["division"]
    assert sum(edge.values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        predict_cell(report, 2., True, -3., 0., "F")
