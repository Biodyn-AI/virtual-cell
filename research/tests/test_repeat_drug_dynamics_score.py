import numpy as np
from repeat_drug_dynamics_score import summarize


def test_each_acquisition_and_dose_has_one_vote():
    p = np.array(["p"] * 3 + ["q"])
    c = np.array(["A"] * 4)
    d = np.array([1.0, 1.0, 2.0, 1.0])
    names = ["persistence", "nominee"]
    pred = np.array([[0.0, 0.0, 4.0, 8.0], [1.0, 1.0, 1.0, 1.0]])
    obs = np.zeros(4)
    output = summarize(names, pred, obs, p, c, d, 1, False, 128)
    assert np.isclose(output["mae"]["persistence"], 5.0)
    assert np.isclose(output["gain_best"], 4.0)


def test_well_resampling_matches_direct_draws_across_batch_boundary():
    n = 1301
    names = ["recent_24h", "nominee"]
    pred = np.array([[0.0, 2.0, 4.0], [1.0, 0.5, 2.0]])
    truth = np.zeros(3)
    scored = summarize(
        names, pred, truth, ["u"] * 3, ["d"] * 3, [1.0] * 3, 1, True, draws=n
    )
    raw_draws = np.random.default_rng(942917).choice(np.arange(3), (n, 3), replace=True)
    diff = np.abs(pred[0, raw_draws]).mean(1) - np.abs(pred[1, raw_draws]).mean(1)
    np.testing.assert_allclose(scored["CI97.5"], np.quantile(diff, [0.0125, 0.9875]))
