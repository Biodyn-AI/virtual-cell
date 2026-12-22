from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from math import isclose, sqrt
from min_count_residual import forecast, predict_panel


def test_primary_is_a_half_log_residual():
    # Constant 10→10 reference trajectories imply a flat donor forecast in both periods.
    donors=[([10.], [10.], [10.]), ([10.],[10.],[10.])]
    p=forecast([10.],[20.],donors)
    assert isclose(p["density"],20.)
    assert isclose(p["half_recent_residual"],20.5*sqrt(20.5/10.5)-.5)
    assert isclose(p["half_recent_residual"],p["half_site_residual"])


def test_held_future_and_sibling_cannot_enter_own_prediction():
    sites={w:[dict(zip([3,9,15],[5,10,13])),dict(zip([3,9,15],[6,8,12]))] for w in ("A","B","C","D")}
    before=predict_panel(sites,(9,))["A|9"]
    sites["A"][0][15]=9999
    sites["A"][1][15]=0
    after=predict_panel(sites,(9,))["A|9"]
    assert before==after


def test_zero_well_stays_finite_and_nonnegative():
    donor=[([0.],[0.],[0.]),([12.],[13.],[14.])]
    p=forecast([0.],[0.],donor)
    assert all(0.<=value<5. for value in p.values())


def test_six_hour_normal_entry_point_matches_held_well_forecast_and_ignores_future():
    from hms_growth_adaptive_predict import predict
    def site(counts):
        return {"hours":[3,9,15],"counts":counts}
    doc={"held_id":"A","receiving":[site([10,20,9999]),site([5,8,9999])],
         "donors":{"B":[site([9,12,16]),site([4,8,9])],"C":[site([7,10,11]),site([5,6,8])]}}
    raw=forecast([10,5],[20,8],[([9,4],[12,8],[16,9]),([7,5],[10,6],[11,8])])
    for name,key in (("density","density"),("matched","plain_peers"),("density-recent-error","half_recent_residual")):
        output=predict(doc,name,9,6)
        assert isclose(output["total_count"],raw[key]) and isclose(output["forecast"],raw[key]/2)
    doc["donors"]["A"]=doc["receiving"]
    import pytest
    with pytest.raises(ValueError,match="held"):
        predict(doc,"density",9,6)


def test_six_hour_counts_require_measured_receiving_clocks():
    from hms_growth_adaptive_predict import predict
    import pytest
    with pytest.raises(ValueError,match="measured"):
        predict({"held_id":"A","receiving":[{"hours":[3,8,10],"counts":[10,17,21]}],
                 "donors":{"B":[{"hours":[3,9,15],"counts":[5,7,9]}]}},"density",9,6)
