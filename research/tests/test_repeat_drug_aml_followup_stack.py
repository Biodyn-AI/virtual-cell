import numpy as np
from repeat_drug_aml_followup_stack import apply_weights, fit_weights


def test_minimax_domain_weights_equalize_relative_regret():
    predictions = np.array(
        [[0, 0, 2, 2], [4, 4, 0, 0], [4, 4, 0, 0], [4, 4, 0, 0]], float
    )
    y = np.zeros(4)
    site = np.array(["a", "a", "b", "b"])
    family = np.array(["a1", "a2", "b1", "b2"])
    w = fit_weights(predictions, y, site, family)
    # The equal public reference makes the optimum 1/3 on the first estimator in both groups.
    assert np.isclose(w["minimax"][0], 1 / 3)
    assert np.isclose(np.sum(w["historic_minimax_half"]), 1)
    fixed = apply_weights(predictions, w)
    assert np.allclose(
        fixed["historic_minimax_half"],
        np.array(w["historic_minimax_half"]) @ predictions,
    )


def test_perfect_component_wins_source_optimization_without_extra_query_labels():
    y = np.array([0.1, 0.2, 0.3, 0.4])
    pred = np.vstack([y + 1, y + 2, y + 3, y])
    s = np.array(["A", "A", "B", "B"])
    f = np.array(["a", "b", "c", "d"])
    w = fit_weights(pred, y, s, f)
    assert w["minimax"][3] > 0.99999
    assert np.isclose(w["historic_minimax_half"][3], 0.5)
    assert w["without_copula"][3] == 0
