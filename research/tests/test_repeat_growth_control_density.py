import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_control_density import density_forecasts, identify_density


def test_reciprocal_density_equation_recovers_known_next_count():
    starts = np.linspace(20, 200, 19)
    step = lambda x: x / (0.4 + 0.001 * x)
    slope, _, support = identify_density(starts, step(starts))
    assert slope == pytest.approx(0.001)
    assert support == 19
    frame = pd.DataFrame(
        dict(
            count24=starts - 1,
            count48=step(starts) - 1,
            well=[str(j) for j in range(len(starts))],
            dose=0.0,
            drug="vehicle",
            background="A",
            acquisition="a",
            plate="a",
            site="S",
            line="L",
        )
    )
    treated = frame.iloc[:1].assign(
        dose=1.0, drug="drug", well="added", count24=79.0, count48=119.0
    )
    expected = -np.log2(80 / 120 + 0.001 * (120 - 80))
    row = density_forecasts(pd.concat([frame, treated])).query("dose > 0").iloc[0]
    assert row.control_logistic == pytest.approx(expected)
    assert row.control_wells == 19
    with pytest.raises(ValueError, match="72"):
        density_forecasts(frame.assign(count72=12))


def test_no_variation_or_no_reference_returns_observed_rate():
    assert identify_density(np.ones(6), np.repeat(2.0, 6)) == (0.0, 1.0, 0)
    frame = pd.DataFrame(
        [
            dict(
                site="S",
                plate="p",
                line="l",
                drug="d",
                dose=1.0,
                acquisition="p",
                background="b",
                well="x",
                count24=49.0,
                count48=99.0,
            )
        ]
    )
    row = density_forecasts(frame).iloc[0]
    assert row.control_logistic == row.control_gompertz == pytest.approx(1.0)
    assert row.control_wells == 0
