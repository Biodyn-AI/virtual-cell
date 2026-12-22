from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_damped_forecast_reproduces_exponent_and_cannot_exceed_cap():
    from hms_growth_adaptive import forecasts,CAP
    t=np.arange(0.,25.,2.)
    n=100*np.exp(.03*t)-.5
    p=forecasts(t,n,[36.])
    assert p["damped12"][0]==pytest.approx(100*np.exp(.03*36)-.5)
    burst=100*np.exp(.1*t)-.5
    p=forecasts(t,burst,[36.])
    assert p["damped12"][0]==pytest.approx((burst[-1]+.5)*np.exp(12*CAP)-.5)
    assert p["recent_exp"][0]>p["damped12"][0]


def test_receiving_prefix_strict_and_declining_rates_give_smaller_projection():
    from hms_growth_adaptive import forecasts,prefix
    t=np.array([1.,7.,13.,19.,23.])
    c=np.array([100.,145.,195.,230.,244.])
    a=prefix(t,c,19.)
    b=prefix(t,[100.,145.,195.,230.,1e10],19.)
    assert np.array_equal(a[1],b[1])
    p=forecasts(t,c,[36.])
    assert p["damped12"][0]<p["recent_exp"][0]


def test_field_count_uses_real_positions_and_one_based_span():
    from hms_growth_adaptive import field_counts
    tracks=[SimpleNamespace(trace_start=1,trace_end=3,raw=np.array([[15,12],[np.nan,8],[20,16],[2,3]])),
            SimpleNamespace(trace_start=3,trace_end=4,raw=np.array([[np.nan,8],[np.nan,5],[0,14],[9,10]]))]
    mask,span=field_counts(tracks)
    assert list(mask)==[1,0,2,1]
    assert list(span)==[1,1,2,1]


def test_harvard_means_count_repeated_rows_once_and_use_published_control():
    from hms_growth_adaptive import hms_curves
    observations=[("1",2,"A01","drug",.2,50,20),("1",2,"A01","drug",.2,50,40),
                  ("1",2,"A02","drug",.2,50,90),("1",2,"B01","-",0,50,125)]
    panel=hms_curves(observations)
    assert panel["1"]["drug@0.2"]["counts"]==[60.]
    assert panel["1"]["vehicle"]["counts"]==[50.]


def test_history_selection_normalizes_weights_and_ignores_target():
    from hms_growth_adaptive_selection import select_curve
    t=np.arange(0.,26.,2)
    c=100+t
    selected,weights=select_curve(t,c,[36.])
    assert sum(weights.values())==pytest.approx(1.)
    assert weights["recent_linear"]>weights["persistence"]
    assert 118<selected[0]<140


def test_adjusted_peer_fold_equals_plain_for_identical_prefix_growth():
    from hms_growth_adaptive_selection import corrected_fold
    curve={"hours":list(np.arange(0.,50.,2.)),"counts":list(100*np.exp(.03*np.arange(0.,50.,2.))-.5)}
    assert corrected_fold(curve,24,48,.03)==pytest.approx(np.exp(.03*24))
    assert corrected_fold(curve,24,48,.04)>np.exp(.03*24)


def test_adaptive_rule_uses_fast_sustained_growth_and_validates_time():
    from hms_growth_adaptive_transfer import rule
    t=np.arange(0.,25.,2.)
    fast=100*np.exp(.048*t)-.5
    select=rule(t,fast,24,[48])
    assert select["regime"]=="recent_capped"
    assert select["clock_method"]=="recent_capped"
    t2=np.arange(0.,49.,2.)
    n=100+5*t2
    slow=rule(t2,n,48,[72])
    assert slow["regime"]=="recent_linear"
    assert slow["clock_method"]=="recent_linear"
    assert slow["prefix_regime"]==pytest.approx([460.])


def test_pooled_peer_does_not_overweight_fast_sparse_site():
    from hms_growth_adaptive_transfer import pooled_fold
    def series(n):
        return {"hours":[0.,24.,48.],"counts":n}
    assert pooled_fold([series([2,2,20]),series([100,100,120])],24,48)==pytest.approx(141/103)


def test_donor_coefficient_excludes_held_record_and_handles_no_variation():
    from hms_growth_adaptive_donors import coefficient
    groups={"vehicle":{"a":(.1,.2),"b":(.5,.6),"held":(100,-100)}}
    x=coefficient(groups,"held")
    groups["vehicle"]["held"]=(1e6,1e6)
    assert coefficient(groups,"held")==pytest.approx(x)
    assert .5<x<1
    assert coefficient({"vehicle":{"a":(.1,.2),"b":(.1,.6)}},"held")==.5


def test_callable_matches_early_cap_and_rejects_self_as_donor():
    from hms_growth_adaptive_predict import predict
    t=np.arange(0.,50.,2)
    n=100*np.exp(.048*t)-.5
    curve={"hours":t,"counts":n}
    document={"held_id":"a","receiving":[curve]}
    out=predict(document,"harvard-clock",24,24)
    assert out["forecast"]==pytest.approx(n[24])
    n[t>24]=1.e8
    assert predict(document,"harvard-clock",24,24)["forecast"]==pytest.approx(out["forecast"])
    with pytest.raises(ValueError,match="held"):
        predict({**document,"donors":{"a":[curve]}},"matched",24,24)


def test_occupancy_fit_excludes_all_sites_from_held_well_and_handles_constant_count():
    from hms_growth_adaptive_occupancy import density_fit
    donors={"a":[(10,20),(30,38)],"b":[(12,22),(33,40)],"c":[(10,1e5),(50,1.)]}
    fit=density_fit(donors,"c")
    assert fit[2]<0
    donors["c"]=[(50,1e10)]
    assert density_fit(donors,"c")==pytest.approx(fit)
    assert density_fit({"a":[(12,30)],"b":[(12,22)]},"c")[2]==0.


def test_density_cli_prediction_uses_each_distinct_donor_well_once():
    from hms_growth_adaptive_predict import predict
    from hms_growth_adaptive_occupancy import density_fit
    def c(n):
        return {"hours":[0,12,24,48],"counts":n}
    doc={"held_id":"x","receiving":[c([10,15,20,99])],"donors":{"a":[c([7,9,12,25])],"b":[c([11,15,30,35])]}}
    x,y,b=density_fit({"a":[(12,25)],"b":[(30,35)]},"x")
    assert predict(doc,"density",24,24)["forecast"]==pytest.approx(20.5*2**(y+b*(np.log2(20.5)-x))-.5)
