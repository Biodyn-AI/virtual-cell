import numpy as np
import pytest
from repeat_erythrocyte_storage_models import compartment, observed_rate, windows


def example():
    return {
        "glucose1": 30.0,
        "glucose2": 25.0,
        "lactate1": 5.0,
        "lactate2": 15.0,
        "hct1": 0.6,
        "hct2": 0.6,
        "day1": 0.0,
        "day2": 7.0,
        "requested_day": 14.0,
    }


def test_closed_carbon_balance_with_same_compartment_and_saturating_limits():
    x = example()
    g, l = compartment(
        x, km=0.0, ki=np.inf, yield_lactate=2.0, partition=(1.0, 1.0), mix=0.5
    )
    assert (g, l) == pytest.approx((20.0, 25.0))
    assert 2 * (x["glucose2"] - g) == pytest.approx(l - x["lactate2"])


def test_physical_forecast_stops_at_substrate_exhaustion():
    x = example()
    x.update(glucose2=0.1, requested_day=99.0)
    g, l = compartment(
        x, km=0.0, ki=np.inf, yield_lactate=2.0, partition=(1.0, 1.0), mix=1.0
    )
    assert (g, l) == pytest.approx((0.0, 15.2))
    assert observed_rate(x).shape == (2,)


def test_one_history_attaches_only_its_own_future_to_an_elapsed_clock():
    import pandas as pd

    rows = pd.DataFrame(
        {
            "site": ["A"] * 4,
            "arm": ["x"] * 4,
            "day": [1, 7, 14, 21],
            "glucose": [30, 25, 20, 16],
            "lactate": [5, 12, 17, 20],
        }
    )
    issued = windows(rows)
    assert issued[["day1", "day2", "requested_day"]].to_numpy().tolist() == [
        [0, 6, 13],
        [0, 7, 14],
    ]
    assert issued[["glucose2", "glucose3"]].to_numpy().tolist() == [[25, 20], [20, 16]]


def test_receiving_donors_cannot_supply_each_others_features():
    import pandas as pd
    from repeat_erythrocyte_storage_models import empirical

    curves = []
    for site, arm in [("a", "x"), ("b", "y")]:
        for day in (0, 7, 14, 21):
            curves.append(
                {
                    "site": site,
                    "arm": arm,
                    "day": day,
                    "glucose": 30 - day / 3,
                    "lactate": 5 + day * 2 / 3,
                }
            )
    train = windows(pd.DataFrame(curves))
    one = pd.DataFrame([dict(**example(), site="new", id="one")])
    other = one.copy()
    other.loc[0, "id"] = "two"
    other.loc[0, "glucose1"] = 0.0
    single = empirical(train, one)
    paired = empirical(train, pd.concat([one, other], ignore_index=True))
    for k in single:
        np.testing.assert_allclose(single[k][0], paired[k][0], rtol=1e-8, atol=1e-8)
