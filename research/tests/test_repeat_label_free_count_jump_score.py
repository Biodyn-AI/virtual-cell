import numpy as np
from repeat_label_free_count_jump_score import exact_date_margins
from repeat_label_free_count_score import evaluate


def test_strongest_rival_and_exact_sign_use_dates():
    y = np.zeros(6)
    p = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2]])
    dates = np.array(["a", "a", "b", "b", "c", "c"])
    exact = exact_date_margins(["cell", "r1", "r2"], p, y, dates, "cell")
    assert exact["all_other_models_maximum_exact_p"] == 0.125
    assert exact["rivals"]["r1"]["improved_dates"] == 3
    report = evaluate(["cell", "r1", "r2"], p, y, dates, "cell", family=54)
    assert np.isclose(report["one_sided_tail"], 0.05 / (54 * 55 * 2))
