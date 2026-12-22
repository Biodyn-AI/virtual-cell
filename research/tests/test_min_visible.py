from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_each_visible_track_included_and_no_future_measurement_is_read():
    from min_visible_source import feature_rows
    vis=np.ones((3,45),bool)
    vis[1,:9]=False
    vis[1,12]=False
    vis[2,:20]=False
    ratios=np.where(vis,np.arange(45)[None,:]+1.,np.nan)
    birth=np.array([-1,9,-1])
    rows=feature_rows(vis,ratios,birth,20)
    assert rows[:,0].tolist()==[1,2,3]
    assert rows[:,1].tolist()==[-1,2.2,-1]
    assert rows[:,2].tolist()==[4.,2.2,0.]
    assert rows[:,3].tolist()==[4.,1.4,0.]
    assert rows[0,4]==19. and rows[0,5]==4.
    assert np.isnan(rows[1,5]) and np.isnan(rows[2,4])
    ratios[:,21:]=9999;vis[:,21:]=False
    np.testing.assert_equal(feature_rows(vis,ratios,birth,20),rows)


def test_count_matching_uses_equal_site_donors_and_positive_counts():
    from min_visible_model import density_parameters,density_estimate
    y=np.array([10.,10.,20.,20.])
    observed=np.array([4.,4.,8.,8.])
    assert density_estimate(density_parameters(y,observed,False),10.,fold=False)==pytest.approx(4.)


def test_undocumented_age_and_missing_reporters_have_finite_predictions():
    from min_visible_model import design
    rows=np.array([[1,-1,.2,.2,np.nan,np.nan],[2,3.,3.,.6,1.2,np.nan]])
    for mode in ("age","tracking","availability","level","history"):
        x=design(rows,np.array([8,8]),mode)
        assert np.isfinite(x).all()
    assert design(rows[:1],np.array([8]),"history").shape[1] == x.shape[1]


def test_logodds_calibration_preserves_ranking_and_matches_the_predicted_total():
    from min_visible_calibration import anchor
    p=np.array([.02,.25,.5,.85])
    fixed,half=anchor(p,1.25)
    assert fixed.sum()==pytest.approx(1.25)
    assert np.all(np.diff(fixed)>0) and 1.25<half.sum()<p.sum()
    same,_=anchor(p,p.sum())
    np.testing.assert_allclose(p,same)


def test_origin_track_predictions_do_not_require_labels_or_unobserved_births():
    from min_visible_calibration import track_array
    rows=[dict(id=1,observed_hours=1.2,segment_hours=.6,cdk2=1.1),
          dict(id=2,age_hours=6.2,observed_hours=6.2,segment_hours=6.2,cdk2=1.6,prior_cdk2=1.1)]
    x=track_array(rows,8)
    assert x[0,1]==-1 and np.isnan(x[0,5])
    assert x[1,1]==6.2
    with pytest.raises(ValueError):track_array([rows[0],rows[0]],8)
    with pytest.raises(ValueError):track_array([dict(rows[0],observed_hours=.1,segment_hours=1.5)],8)


def test_net_count_replaces_only_the_density_based_visible_division_term(monkeypatch):
    import min_visible_calibration as model
    rows=[dict(id=i,observed_hours=.8,segment_hours=.8) for i in range(10)]
    p=np.full(10,.2)
    monkeypatch.setattr(model,"predict_field",lambda *a:{m:p for m in ("tracking","history","tracking_anchor")})
    refs={w:[dict(current_count=10,next_count=13,origin_divisions=3)] for w in ("2","3")}
    doc={"tracks":rows,"hour":8,"count_donors":refs}
    count=model.public_forecast(doc,{},"1")["net_count"]
    assert count["density_only"]==pytest.approx(13.) and count["expected_nuclei"]==pytest.approx(12.)
    doc["count_donors"]["1"]=refs["2"]
    with pytest.raises(ValueError,match="held well"):model.public_forecast(doc,{},"1")
