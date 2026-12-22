from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_demand_rescaling_preserves_all_other_capacities_and_reference():
    from simulate_maycotte_atp import effective_demand
    original = {"ATPase_Vmax": .2, "HK1_Vmax": 20.}
    adjusted = effective_demand(original, 30., 3.)
    assert adjusted == {"ATPase_Vmax": 2., "HK1_Vmax": 20.}
    assert original["ATPase_Vmax"] == .2
    with pytest.raises(ValueError):
        effective_demand(original, 30., 0.)


def test_bar_readout_subtracts_two_boundaries_in_source_coordinates():
    from score_maycotte_atp import bar_readout
    assert bar_readout(lower_y=100,upper_y=80,zero_y=100,tick_y=50,tick=20)==pytest.approx(8.)
    assert bar_readout(lower_y=80,upper_y=50,zero_y=100,tick_y=50,tick=20)==pytest.approx(12.)
    with pytest.raises(ValueError):
        bar_readout(lower_y=50,upper_y=80,zero_y=100,tick_y=50,tick=20)


def test_finite_demand_positive_bath_can_use_a_bounded_jacobian():
    from types import SimpleNamespace
    import numpy as np
    from simulate_maycotte_atp import effective_demand, finite
    with np.load(finite.ROOT/finite.energy.RAW, allow_pickle=False) as raw:
        initial = raw["fine_baseline_states"][:,-1].copy()
    initial[finite.NAMES.index("Glucose_media")] = .0175
    parameters = effective_demand(finite.core.nominal_parameters(), 12., 1.)
    laws = {"DUSP6":dict(mRNA="m_DUSP6", reaction="DUSP6", kappa=.01, Km=100., source_volume_L=5.25e-12)}
    signal = SimpleNamespace(sol=lambda _:np.array([10.,.001]))
    states, audit = finite.funding_simulation(signal, ["EIF4E","m_DUSP6"], laws, {"DUSP6":381},
        initial, "tight", False, minutes=[0,5,15], parameters=parameters, bounded_numeric_jacobian=True)
    assert states.shape == (29,3) and states[finite.NAMES.index("NTP")].min() > .001
    assert max(x["max_abs_drift_M"] for x in audit["conservation"].values()) < 1e-10
