from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_adjusted_probabilities_match_marginal_risk_and_preserve_rank():
    from pulse_exit_calibration import offset
    from scipy.special import expit
    eta=np.array([-4.,.4,.2,8.])
    p=expit(eta+offset(eta,.23))
    assert np.mean(p)==pytest.approx(.23,abs=1e-9)
    assert np.array_equal(np.argsort(p),np.argsort(eta))


def test_molecular_inputs_ignore_fate_and_future_names():
    from pulse_exit_calibration import features
    row=dict(cdk2=1.1,prior_cdk2=1.4,duration=4,exit=True)
    assert np.array_equal(features([row],"two_windows"),features([{**row,"exit":False,"future":21.}],"two_windows"))


def test_public_cohort_prediction_checks_scope_and_matches_the_population_clock():
    from pulse_exit_calibration import predict_batch
    path=Path(__file__).resolve().parents[1]/"results/pulse_exit_calibration_frozen.json.gz"
    from lineage_clock import load
    fitted=load(path)["models"]
    cells=[{"id":"A","cdk2":.8,"prior_cdk2":1.3},{"id":"B","cdk2":1.6,"prior_cdk2":1.4}]
    result=predict_batch(fitted,"HU",4,2,cells)
    assert np.mean([r["exit_probability"] for r in result["cells"]])==pytest.approx(result["population_estimate"])
    with pytest.raises(ValueError,match="unique"):
        predict_batch(fitted,"HU",4,2,cells*2)
    with pytest.raises(ValueError,match="positive"):
        predict_batch(fitted,"HU",4,2,[{**cells[0],"cdk2":0}])
