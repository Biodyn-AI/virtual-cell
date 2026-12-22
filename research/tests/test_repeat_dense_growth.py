import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth import (
    GROUP,
    CLOCKS,
    grouped_counts,
    logistic,
    trajectories,
    feature_packet,
)


def test_exact_logistic_forecast_for_known_capacity():
    k = 100.0
    # Work in counts+1 exactly as the production recurrence does.
    density = k / (1 + 3.0 * 0.8 ** np.arange(7))
    pred = logistic(density[None, :5] - 1, k, 2)
    assert pred[0] == pytest.approx(np.log2(density[6] / density[4]), abs=1e-12)


def test_same_dose_distinct_sorted_states_and_held_clock_gate():
    frame = pd.DataFrame(
        [
            dict(
                site="test",
                plate="p",
                line="l",
                drug="x",
                dose=1.0,
                state=s,
                acquisition="bio",
                well=s + str(i),
                **{f"count{c}": 20.0 + i + c / 12 for c in (0, 12, 24, 36, 48)},
            )
            for s in ("low", "high")
            for i in range(2)
        ]
    )
    a = grouped_counts(frame)
    assert len(a) == 2 and set(a.state) == {"low", "high"}
    with pytest.raises(ValueError, match="72"):
        grouped_counts(frame.assign(count72=0.0))
    rules, details = trajectories(a)
    for v in rules.values():
        assert np.isfinite(v).all()
    packet = feature_packet(a, rules)
    assert packet.shape[0] == 2 and np.isfinite(packet).all()
    assert len(details) > 0
