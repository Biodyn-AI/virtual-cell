import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_phenopop import eligible_curves, future_population


def test_pulse_and_sort_states_get_separate_treated_curves_with_same_vehicle():
    rows = []
    for arm, state, i in [
        ("control", "vehicle", 0),
        ("single", "low", 1),
        ("single", "high", 2),
        ("combination", "other", 3),
    ]:
        rows.append(
            dict(
                site="L",
                plate="p",
                acquisition="p",
                line="l",
                background="b",
                group_id=str(i),
                arm=arm,
                state=state,
                drug="d",
                dose=0 if i == 0 else 8.5,
                **{f"count{h}": 100 + i for h in (0, 12, 24, 36, 48)},
            )
        )
    table = pd.DataFrame(rows)
    curves = eligible_curves(table)
    assert [(g["id"], g["control"]) for g in curves] == [("1", "0"), ("2", "0")]


def test_original_mixture_projection_uses_true_assay_origin_and_observed_initial_size():
    def population(params, dose, t):
        return np.exp(np.outer(np.repeat(params[0], len(dose)), t))

    p = [0.25, 0.01, 1, 1, 1, 0.02, 1, 1, 1]
    obs = future_population([0.0, 8.5], [30.0, 60.0], p, 2, population)
    assert np.allclose(
        obs, np.array([30.0, 60.0]) * (0.25 * np.exp(0.72) + 0.75 * np.exp(1.44))
    )
