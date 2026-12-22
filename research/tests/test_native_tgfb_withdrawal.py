import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_upstream_program_is_continuous_or_switches_at_the_requested_boundary():
    from simulate_native_tgfb_withdrawal import release_input
    assert release_input(0, 0) == 0
    assert release_input(0, 5) == 1
    assert release_input(5 * 86400, 5) == pytest.approx(.5)
    assert release_input(10 * 86400, math.inf) == 1
    with pytest.raises(ValueError):
        release_input(-1, 5)


def test_ntp_event_with_a_nearly_depleted_sugar_preserves_both_coordinates():
    import numpy as np
    from scipy.integrate import solve_ivp
    from vhcell.finite_metabolic_solver import solve_until_ntp_reserve
    def rates(t, x):
        assert x[1] > 0
        return np.array([-1.e-9, -8 * x[1]])
    initial = np.array([6.e-9, 2.e-5])
    sol = solve_until_ntp_reserve(rates, (0., 10.), initial, ntp_index=0, positive_index=1,
                                  solver=solve_ivp, method="BDF", dense_output=True, rtol=1.e-8,
                                  atol=np.array([1.e-16, 1.e-16]))
    assert sol.status == 1 and sol.t[-1] == pytest.approx(5.)
    assert sol.sol(5.)[1] == pytest.approx(initial[1]*math.exp(-40), rel=1e-5, abs=0)
    assert sol.y_events[0][0] == pytest.approx(sol.y[:, -1], abs=1.e-30)


def test_either_energy_currency_can_end_long_resource_accounting():
    import numpy as np
    from scipy.integrate import solve_ivp
    from vhcell.finite_metabolic_solver import solve_until_ntp_reserve
    for rates, first in (([-1.e-9, -.1e-9], 0), ([-.1e-9, -1.e-9], 1)):
        def use(t, x):
            assert min(x) > 0
            return np.array(rates)
        sol = solve_until_ntp_reserve(use, (0, 10), np.array([6.e-9, 6.e-9]), ntp_index=0,
                                      companion_index=1, solver=solve_ivp, method="BDF", dense_output=True,
                                      rtol=1.e-8, atol=np.full(2, 1.e-16))
        assert sol.status == 1 and sol.t[-1] == pytest.approx(5.)
        assert sol.y[first,-1] == pytest.approx(1.e-9, abs=1.e-15)


def test_supported_clocks_require_both_vehicle_and_treatment_to_remain_funded():
    from score_native_tgfb_withdrawal import supported_clocks
    valid = {"induction": {"reserve_crossing_minutes": None}, "recovery": {"reserve_crossing_minutes": None}}
    early = {**valid, "recovery": {"reserve_crossing_minutes": 8*1440}}
    assert supported_clocks((0,6,12,18), valid, early) == [0,6]
    assert supported_clocks((0,6), {"induction": {"reserve_crossing_minutes": 5.}, "recovery": None}, valid) == []
