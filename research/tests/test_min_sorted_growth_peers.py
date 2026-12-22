from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_available_peer_rates_exclude_held_and_missing_measurements():
    from min_sorted_growth_peers import peer_predictions
    key = "high:1"
    peers = ["high:2","high:3","high:4","high:5"]
    rate = {"high:1":.03, "high:2":.04, "high:3":.05, "high:4":.06, "high:5":.07}
    fold = {"high:1":1e10, "high:2":np.exp(.03*24), "high:3":np.exp(.04*24), "high:4":None, "high:5":np.exp(.06*24)}
    lags = dict.fromkeys(rate,24)
    donors,raw,delta = peer_predictions(key,peers,fold,rate,lags)
    assert donors==["high:2","high:3","high:5"]
    assert raw==pytest.approx(np.exp(24*(.03+.04+.06)/3))
    assert delta==pytest.approx(np.exp(24*.02))
    fold["high:5"]=None
    assert peer_predictions(key,peers,fold,rate,lags)==(["high:2","high:3"],None,None)
    with pytest.raises(ValueError,match="held"):
        peer_predictions(key,peers+[key],fold,rate,lags)


def test_logistic_prefix_reconstructs_exact_curve_even_with_held_data_replaced():
    from min_sorted_growth_peers import logistic_forecast
    t = np.arange(0,50,.2)
    y = 100/(.15+.85*np.exp(-.085*t))
    predictions, rate, inverse_capacity = logistic_forecast(t,y,[24.,36.,48.])
    assert predictions==pytest.approx(100/(.15+.85*np.exp(-.085*np.array([24.,36.,48.]))),rel=1e-5)
    y[t>24]=1e8
    assert logistic_forecast(t,y,[24.,36.,48.])[0]==pytest.approx(predictions)
    assert rate==pytest.approx(.085,rel=1e-5)
    assert inverse_capacity==pytest.approx(.15,rel=1e-5)


def test_gap_diagnostics_localize_inserted_multiplicative_step():
    from min_sorted_growth_gap import inspect_gap
    t = np.r_[np.arange(.2,32.31,.2),np.arange(34.9,61.2,.2)]
    n = 50*np.exp(.033*t)*(np.where(t>34,.8,1.))
    info = inspect_gap(t,n)
    assert info["gap_hours"]==pytest.approx(2.7)
    assert info["log2_observed_over_expected"]==pytest.approx(np.log2(.8),abs=2e-6)
    assert info["pre_rate"]==pytest.approx(.033,abs=1e-7)
    assert info["post_rate"]==pytest.approx(.033,abs=1e-7)
