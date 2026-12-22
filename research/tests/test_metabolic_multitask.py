import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from forecast_metabolic_multitask import forecast_medium, transfer_medium


def test_growth_integrates_exchange_and_enforces_resource_limit():
    feed = {"glucose": 5., "glutamine": 3., "lactate": 10.}
    early = {"glucose": 3., "glutamine": 2., "lactate": 12.}
    curves = forecast_medium(feed, early, math.log(2)/24, 24, 48)
    assert curves["linear"] == {"glucose": 1., "glutamine": 1., "lactate": 14.}
    assert curves["integrated_biomass"] == {"glucose": 0., "glutamine": 0., "lactate": 16.}
    first_order = curves["substrate_limited"]
    assert first_order["glucose"] == pytest.approx(3 * (3 / 5)**2)
    assert first_order["lactate"] == pytest.approx(12 + 3 - first_order["glucose"])


def test_unequal_windows_and_zero_growth_agree_with_a_linear_exchange_law():
    feed = {"glucose": 5., "glutamine": 3., "lactate": 0.}
    early = {"glucose": 4., "glutamine": 3., "lactate": 1.}
    pred = forecast_medium(feed, early, 0., 6., 9.)
    assert pred["integrated_biomass"] == pred["linear"]
    assert pred["linear"]["glucose"] == 3.5
    assert pred["substrate_limited"]["glutamine"] == 3.
    with pytest.raises(ValueError):
        forecast_medium(feed, early, 0., 6., 5.)


def test_no_glucose_depletion_leaves_lactate_on_per_cell_exchange_law():
    feed = {"glucose": 5., "glutamine": 3., "lactate": 0.}
    early = {"glucose": 5., "glutamine": 2., "lactate": 1.}
    curves = forecast_medium(feed, early, 0., 24, 48)
    assert curves["substrate_limited"]["lactate"] == 2.


def test_transfer_uses_signed_net_export_and_keeps_growth_coupled_amino_acids():
    base = {"glucose": -100., "lactate": 150., "alanine": 5., "serine": -7.}
    pred = transfer_medium(base, -80., native_yield=2.)
    assert pred["growth_native_yield"]["lactate"] == 110.
    assert pred["growth_control_yield"]["lactate"] == 120.
    assert pred["growth_native_yield"]["serine"] == -7.
    assert pred["glucose_scaled"]["alanine"] == 4.
    assert "glucose" not in pred["control"]
    with pytest.raises(ValueError):
        transfer_medium(base, 80., 2.)


def test_fitted_integrated_flux_recovers_exponential_curve_and_linear_limit():
    from forecast_metabolic_multitask import project_exchange
    clocks = [22.,24.,26.]
    mu = .05
    values = [2 + 3*math.expm1(mu*(t-22)) for t in clocks]
    assert project_exchange(clocks, values, [28.,30.], mu) == pytest.approx(
        [2+3*math.expm1(mu*(t-22)) for t in (28.,30.)])
    assert project_exchange(clocks,[7.,5.,3.],[28.,30.],0.) == pytest.approx([1.,0.])
    with pytest.raises(ValueError):
        project_exchange([1.,1.],[1.,2.],[3.],mu)


def test_corrected_tracer_observer_and_experimental_bar_reader():
    import numpy as np
    from score_metabolic_tracers import measured_labeled_fraction, direct_glycolysis
    assert direct_glycolysis(.95) == pytest.approx(.475)
    assert direct_glycolysis(0.) == 0.
    with pytest.raises(ValueError):
        direct_glycolysis(1.2)
    rgb = np.full((200,200,3),255,dtype=np.uint8)
    rgb[20,32:197] = 0
    rgb[170,32:197] = 0
    rgb[110:170,36:47] = [0,0,216]       # Experimental M0 occupies 40% of plot height.
    rgb[50:170,48:62] = [210,0,0]        # The adjacent red bar is the authors' fitted model.
    assert measured_labeled_fraction(rgb, .21, 100) == pytest.approx(.60)


def test_decarboxylation_retention_bounds_and_position_neutral_case():
    from score_metabolic_tracers import malate_retention
    assert malate_retention(.4,.2) == pytest.approx((.4,.55,.6))
    assert malate_retention(.2,0.) == pytest.approx((.8,.8,.8))
    with pytest.raises(ValueError):
        malate_retention(.9,.2)
