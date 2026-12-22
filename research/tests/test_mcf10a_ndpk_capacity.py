from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrate_mcf10a_ndpk import calibrated_parameters
from vhcell import glycolysis_minute_reference_v1 as core


def test_measured_hplc_rate_compensates_the_native_laws_saturation():
    sites = 1000
    parameters, details = calibrated_parameters(sites, 5.25e-12)
    state = core.nominal_initial_state()
    state.update(ATP=.005, NDP=.001, ADP=0., NTP=0.)
    rate = core.rates(state,parameters)["NDPK"]
    assert rate == pytest.approx(sites*120*60/(6.02214076e23*5.25e-12))
    assert 0 < details["assay_saturation"] < 1
    assert core.nominal_parameters()["NDPK_Vmax"] == 0.
    with pytest.raises(ValueError):
        calibrated_parameters(-1, 5.25e-12)


def test_the_refunding_scenario_keeps_the_same_parameters_in_the_finite_solver(monkeypatch):
    import simulate_mcf10a_gefitinib as runner
    params = calibrated_parameters(1000,5.25e-12)[0]

    def observe(*args, **kwargs):
        assert kwargs["parameters"] is params
        raise StopIteration

    monkeypatch.setattr(runner.finite, "funding_simulation", observe)
    with pytest.raises(StopIteration):
        runner.funded(None, [], {}, {}, [], "tight", [0,1440], parameters=params)


def test_nucleotide_stop_returns_actual_first_crossing_without_exposing_negative_chemistry():
    import numpy as np
    from scipy.integrate import solve_ivp
    from vhcell.finite_metabolic_solver import solve_until_ntp_reserve

    def exchange(minute, stocks):
        assert stocks[0] > 0
        return np.array([-1.e-6, 1.e-6])

    options = dict(method="BDF", dense_output=True, rtol=1e-8, atol=np.array([1e-12,1e-12]))
    initial = np.array([6.e-6, 1.e-6])
    depleted = solve_until_ntp_reserve(exchange, (0.,30.), initial, ntp_index=0, solver=solve_ivp, **options)
    assert depleted.status == 1
    assert depleted.t[-1] == pytest.approx(5.999)
    assert depleted.y[0,-1] == pytest.approx(1e-9, abs=1e-14)
    assert depleted.y[:,-1].sum() == pytest.approx(initial.sum())
    complete = solve_until_ntp_reserve(exchange, (0.,4.), initial, ntp_index=0, solver=solve_ivp, **options)
    assert complete.status == 0 and complete.t[-1] == 4.


def test_net_phosphate_exchange_uses_chain_moles_and_explicit_compartment_volume():
    from review_mcf10a_ndpk_transfer import net_exchange
    # Two chains each costing four high-energy equivalents in a 2 L example.
    assert net_exchange(.3, .2, {"X": .025}, {"X":{"GTP_to_GDP":4}}, 2.) == pytest.approx(-.05)
    assert net_exchange(.3, .25, {"X": .025}, {"X":{"GTP_to_GDP":4}}, 2.) == pytest.approx(0)
