"""Analytic mass-balance controls before fitting any culture time-course data."""

import math

import pytest

from vhcell.environment import MediumDepletion, predict_medium


def arguments():
    return dict(initial_cells=1e6, dry_mass_pg_per_cell=397, volume_ml=1,
                growth_rate_per_hour=0)


def test_constant_biomass_exchange_preserves_medium_mass_balance():
    prediction = predict_medium([0, 1, 2], {"glucose": 5, "lactate": 0},
                                {"glucose": -1, "lactate": 2}, **arguments())
    assert prediction["concentrations_mM"]["glucose"] == pytest.approx([5, 4.603, 4.206])
    assert prediction["concentrations_mM"]["lactate"] == pytest.approx([0, 0.794, 1.588])


def test_growth_integrates_biomass_instead_of_using_the_final_cell_count():
    inputs = arguments()
    inputs["growth_rate_per_hour"] = math.log(2)
    prediction = predict_medium([0, 1], {"glucose": 5}, {"glucose": -1}, **inputs)
    assert prediction["cells"][-1] == pytest.approx(2e6)
    assert prediction["concentrations_mM"]["glucose"][-1] == pytest.approx(5 - 0.397 / math.log(2))


def test_depletion_is_reported_instead_of_negative_concentration_or_clipping():
    with pytest.raises(MediumDepletion) as caught:
        predict_medium([0, 2], {"glucose": 0.397}, {"glucose": -1}, **arguments())
    assert caught.value.metabolite == "glucose"
    assert caught.value.time_hours == pytest.approx(1)


def test_growth_changes_the_first_depletion_time_consistently():
    inputs = arguments()
    inputs["growth_rate_per_hour"] = math.log(2)
    with pytest.raises(MediumDepletion) as caught:
        predict_medium([0, 2], {"glucose": 0.397}, {"glucose": -1}, **inputs)
    assert caught.value.time_hours == pytest.approx(math.log1p(math.log(2)) / math.log(2))


def test_unknown_or_incomplete_exchange_mapping_is_rejected():
    with pytest.raises(ValueError, match="same metabolites"):
        predict_medium([0, 1], {"glucose": 5}, {"lactate": 2}, **arguments())


@pytest.mark.parametrize("changes", [{"volume_ml": 0}, {"dry_mass_pg_per_cell": -1},
                                      {"initial_cells": 0}, {"growth_rate_per_hour": float("nan")},
                                      {"growth_rate_per_hour": -0.1}])
def test_unsupported_or_nonphysical_culture_parameters_are_rejected(changes):
    inputs = {**arguments(), **changes}
    with pytest.raises(ValueError):
        predict_medium([0, 1], {"glucose": 5}, {"glucose": -1}, **inputs)
