from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_count_noise_can_reverse_a_small_shared_endpoint_innovation():
    from multiculture_count_model import noise_weight
    assert -.5 <= noise_weight(5,5,1) < 0
    assert noise_weight(3000,3000,2) == .5


def test_smoothed_count_exactly_recovers_constant_and_exponential_curves():
    from multiculture_count_model import smooth_count
    const=dict(zip(range(7),[10]*7))
    expo={t:(10.5*1.1**t)-.5 for t in range(7)}
    assert smooth_count([const],6,6)==pytest.approx(10.)
    assert smooth_count([expo],6,6)==pytest.approx(10.5*1.1**12-.5)


def test_held_plate_futures_cannot_change_its_forecasts_or_local_weights():
    from multiculture_count_model import predict_panel
    wells={}
    for group in ("a","b","c","d"):
        for well in (1,2):
            wells[(group,str(well))]=[{h:(1+well)*(h+4)+(ord(group)-97) for h in range(28)}]
    initial=predict_panel(wells,[8],[6,12,18],{})
    for key,sites in wells.items():
        if key[0]=="a":
            for site in sites:
                for h in range(9,28):site[h]=50000+h
    changed=predict_panel(wells,[8],[6,12,18],{})
    for name in ("a/1","a/2"):
        assert initial[name][8]==changed[name][8]
        assert initial[name][8]["learned_signed"]>0.


def test_weight_optimization_prefers_exact_forecasts_and_stays_on_simplex():
    import numpy as np
    from multiculture_count_adaptive import weights
    r=np.array([[.1,0.,-.5],[.2,0.,-.4],[-.1,0.,.7]])
    w=weights(r.T@r/len(r))
    assert all(w>=0) and sum(w)==pytest.approx(1.)
    assert w[1]>max(w[0],w[2])
    assert weights(np.zeros((3,3)))==pytest.approx([1/3]*3)


def test_adaptive_held_future_and_other_same_plate_well_do_not_enter_it():
    from multiculture_count_adaptive import panel
    wells={}
    for group in ("a","b","c","d"):
        for well in (1,2):
            wells[(group,str(well))]=[{h:(1+well)*(h+4)+(ord(group)-97) for h in range(28)}]
    before=panel(wells,(7,13),(6,12,18),{})
    for (group,well),sites in wells.items():
        if group=="a":
            for h in range(14,28):sites[0][h]=1000
            if well=="2":
                for h in range(14):sites[0][h]=200
    after=panel(wells,(7,13),(6,12,18),{})
    for a,b in zip(before,after):
        if a["group"]=="a" and a["well"]=="1":
            assert a["predictions"]==pytest.approx(b["predictions"])


def test_factorial_formula_recovers_pairwise_log_growth_and_single_limits():
    from multiculture_count_combination import factor_forecasts
    rates={"PBS":0.01,"EGF":.08,"OSM":.05,"TGFB":.03,"EGF_OSM":.10,"EGF_TGFB":.07,"OSM_TGFB":.06}
    out=factor_forecasts(("EGF","OSM","TGFB"),rates)
    assert out["pairwise_log"]==pytest.approx(.10+.07+.06-.08-.05-.03+.01)
    assert out["independent"]==pytest.approx(.08+.05+.03-.02)
    assert out["mitogen_dominance"]==pytest.approx(.10)


def test_curve_mixture_never_uses_a_held_combination_donor_or_future_held_count():
    from multiculture_count_combination import forecast
    hours=[k/2 for k in range(49)]
    held={h:[100+h]*4 for h in hours}
    donor={arm:[{h:[100+i*h]*4 for h in hours} for _ in range(2)]
           for i,arm in enumerate(("PBS","EGF","OSM","EGF_OSM"))}
    a=forecast(held,donor,("EGF","OSM"),8)
    for t in hours:
        donor["EGF_OSM"][0][t]=[1.e5]*4
        if t>8:held[t]=[9999]*4
    b=forecast(held,donor,("EGF","OSM"),8)
    assert a==b


def test_ctc_historical_table_must_match_every_visible_marker():
    from multiculture_count_validation import ctc_curves
    movie=dict(table=[[1,0,91,0]],features=[[1,i] for i in range(92)])
    assert ctc_curves({"movies":{"01":movie}})[("01","01")][0][4.5]==1
    movie["features"].pop()
    with pytest.raises(ValueError,match="marker"):ctc_curves({"movies":{"01":movie}})


def test_combinations_exclude_both_sibling_plates_of_each_numbered_acquisition():
    from multiculture_count_combination import run_block
    assert run_block("LI_I_L_054_01_1")==run_block("LI_I_L_054_02_1")
    assert run_block("LI_I_L_054_01_1")!=run_block("LI_I_L_055_01_1")
    assert run_block("LI_I_L_057_02_1")=="057"


def test_normal_triple_prediction_rejects_sibling_plate_and_impossible_inputs():
    from multiculture_count_predict import predict
    bases=("PBS","EGF","OSM","TGFB","EGF_OSM","EGF_TGFB","OSM_TGFB")
    ref={k:[[10]*4 for _ in range(5)] for k in bases}
    doc=dict(origin=8,held_run="LI_I_L_054_02_1",target_prefix=[[10]*4 for _ in range(4)],
             donor_runs={"LI_I_L_055_01_1":ref,"056":ref})
    assert predict(doc)["total_count"]==pytest.approx(40)
    doc["donor_runs"]["LI_I_L_054_01_1"]=ref
    with pytest.raises(ValueError,match="receiving"):predict(doc)
    doc["donor_runs"].pop("LI_I_L_054_01_1")
    doc["target_prefix"][0][1]=-1
    with pytest.raises(ValueError,match="nonnegative"):predict(doc)


def test_all_zero_receiving_counts_have_absolute_error_and_missing_percentage():
    from multiculture_count_model import summaries
    rows=[dict(group="a",predictions={"donor":1.},truth=0)]
    metrics=summaries(rows)
    assert metrics["zero"]==1
    assert metrics["overall"]["donor"]["mae"]==1.
    assert metrics["overall"]["donor"]["mape_nonzero"] is None
