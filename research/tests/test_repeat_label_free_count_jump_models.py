import numpy as np
from repeat_label_free_count_jump_models import choose_nominee, estimators


def test_scale_selection_only_uses_calibration_and_preserves_known_ratio():
    rows = []
    for i in range(10):
        row = {}
        for r in (2, 4, 8):
            for m in (1, 2):
                for pair in ("real", "shift"):
                    for feature in ("chapman", "matched", "union", "bright", "dark"):
                        row[f"match_{pair}_r{r}_m{m}_{feature}"] = i + r * m
        rows.append(row)
    truth = 2 * (1 + np.arange(6) + 2) - 1
    out = estimators(rows[:6], truth, ["a", "a", "b", "b", "c", "c"], rows[6:])
    assert np.allclose(out["coupling/real_chapman"], 2 * (1 + np.arange(6, 10) + 2) - 1)
    assert np.allclose(out["control/shift_chapman"], out["coupling/real_chapman"])


def test_nomination_requires_distinct_historical_outputs_at_two_studies():
    scores = {
        "A": {"coupling/x": 0.1, "coupling/y": 0.2},
        "B": {"coupling/x": 0.1, "coupling/y": 0.2},
        "C": {"coupling/x": 0.1, "coupling/y": 0.2},
        "D": {"coupling/x": 0.1, "coupling/y": 0.2},
    }
    equiv = {
        "A": {"coupling/x": ["ridge"], "coupling/y": []},
        "B": {"coupling/x": [], "coupling/y": []},
        "C": {"coupling/x": ["ridge"], "coupling/y": []},
        "D": {"coupling/x": ["ridge"], "coupling/y": []},
    }
    assert choose_nominee(scores, equiv, "old")["nominee"] == "coupling/y"
