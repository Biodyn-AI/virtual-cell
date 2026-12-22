from pathlib import Path
from math import exp,log
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_integrated_saturation_reconstructs_exact_glucose_and_bounds_depletion():
    from exchange_growth_capacity import substrate
    # With constant population this early series follows C + log(C) = 5 + log(5) - t.
    t = [0,5+log(5)-4-log(4),5+log(5)-3-log(3)]
    target = 5+log(5)-1-log(1)
    assert substrate(t,[5,4,3],target,0,1) == pytest.approx(1)
    assert substrate(t,[5,4,3],100,0,1) >= 0


def test_first_order_per_cell_depletion_reconstructs_exponential():
    from exchange_growth_capacity import substrate
    assert substrate([0,1,2],[5,5/2,5/4],4,0,float("inf")) == pytest.approx(5/16)


def test_lactate_release_has_two_carbon_limit_and_requires_net_utilization():
    from exchange_growth_capacity import lactate_yield
    assert lactate_yield([5,4,3],[0,3,6]) == 2
    assert lactate_yield([0,.01,.015],[0,.5,1]) is None


def test_breast_reader_converts_only_requested_clock():
    from score_exchange_breast_transfer import source_levels
    text = "Table B. Measured extracellular metabolite concentrations for the MCF7 breast cell line at 24-\n"
    for m in ("Glucose","Glutamine","Lactate"):
        text += m + " (N=6)  1 .1 held .3 2 .5 held .2\n"
    selected = source_levels(text,"MCF7",24)
    assert selected["control"]["glucose"] == 1
    assert selected["high_lactate"]["lactate"] == 2
    with pytest.raises(ValueError):
        source_levels(text,"MCF7",48)


def test_callable_medium_forecast_reproduces_all_frozen_breast_outcomes():
    import gzip
    import json
    from predict_external_medium import predict_medium
    root = Path(__file__).resolve().parents[1]
    archive=json.load(gzip.open(root/"results/exchange_breast_frozen.json.gz"))
    for arms in archive["forecasts"]["0"].values():
        for condition, observations in arms.items():
            initial = {"glucose":5., "glutamine":3., "lactate":0. if condition=="control" else 20.}
            series = {m:[value,observations["early"][m]] for m,value in initial.items()}
            report=predict_medium([0,24],series,[48],observations["growth_per_h"])
            assert report[0]["finite_substrate"] == pytest.approx(observations["predictions"]["finite_substrate"])
            assert report[0]["coupled_finite"] == pytest.approx(observations["predictions"]["coupled_finite"])


def test_glutamine_decay_can_explain_cell_free_disappearance_or_constant_cellular_loss():
    from score_glutamine_exchange import medium_decay
    from math import exp
    times=[0,12,24]
    assert medium_decay(times,[3*exp(-.0031*t) for t in times],48,.02) == pytest.approx(3*exp(-.0031*48))
    assert medium_decay(times,[3-.02*t for t in times],48,0,decay=0) == pytest.approx(3-.02*48)


@pytest.mark.parametrize("times,levels,targets,rate", [
    ([0,24], {"glucose":[2,-1]}, [48], .02),
    ([0,24], {"glutamine":[2,1]}, [float("inf")], .02),
    ([0,24], {"glutamine":[2,1]}, [48], float("nan")),
])
def test_predictor_rejects_unphysical_user_measurements(times, levels, targets, rate):
    from predict_external_medium import predict_medium
    with pytest.raises(ValueError):
        predict_medium(times, levels, targets, rate)
