import numpy as np
from repeat_drug_dynamics_fit import design, fit_rules


def test_exponential_rates_and_neighbor_ablation():
    logs = np.stack([np.linspace(1, 3, 9), np.linspace(1, 2, 9), np.ones(9)])
    b = dict(
        site=np.array(["S"] * 3),
        plate=np.array(["P"] * 3),
        line=np.array(["C"] * 3),
        drug=np.array(["vehicle", "A", "A"]),
        dose=np.array([0.0, 1.0, 2.0]),
        well=np.array(list("abc")),
        prefix=logs,
        cutoff=48,
    )
    obs = design(b)
    assert np.allclose(obs["self12"], [1, 0.5, 0])
    assert np.allclose(obs["neighbor12"], [1, 0, 0.5])
    assert np.allclose(fit_rules(obs)["recent_12h"], [1, 0.5, 0])
