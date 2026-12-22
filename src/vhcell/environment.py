"""Extracellular mass balance with explicit culture assumptions.

This is a conditional, constant-exchange baseline. It supplies neither uptake
kinetics nor growth regulation. It stops at depletion instead of extrapolating
unphysical concentrations or pretending that missing regulation predicts zero.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping


class MediumDepletion(ValueError):
    """The constant-rate/growth assumptions cease to be valid at this time."""

    def __init__(self, metabolite: str, time_hours: float):
        self.metabolite = metabolite
        self.time_hours = time_hours
        super().__init__(f"{metabolite} is depleted at {time_hours:.8g} hours; later predictions require a new regime.")


def predict_medium(times_hours: Iterable[float], initial_concentrations_mM: Mapping[str, float],
                   exchange_mmol_gdw_h: Mapping[str, float], *, initial_cells: float,
                   dry_mass_pg_per_cell: float, volume_ml: float,
                   growth_rate_per_hour: float) -> dict:
    """Integrate medium balances analytically for exponential, growth-only cells.

    Positive exchange adds material to the medium; negative exchange consumes
    it. A model adapter must establish this sign from its actual stoichiometry.
    Cell dry mass, culture volume, growth and exchange must be supplied explicitly.
    No source dataset or measured value is baked into this function.
    """
    times = [float(time) for time in times_hours]
    if (len(times) < 2 or times[0] != 0 or not all(math.isfinite(time) for time in times)
            or any(right <= left for left, right in zip(times, times[1:]))):
        raise ValueError("Require a finite increasing time grid beginning at zero.")
    if not initial_concentrations_mM or initial_concentrations_mM.keys() != exchange_mmol_gdw_h.keys():
        raise ValueError("Initial concentrations and exchange rates must specify the same metabolites.")
    for value in (initial_cells, dry_mass_pg_per_cell, volume_ml):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Cell count, dry mass and culture volume must be finite and positive.")
    if not math.isfinite(growth_rate_per_hour) or growth_rate_per_hour < 0:
        raise ValueError("This growth-only baseline requires a finite nonnegative growth rate.")
    if any(not math.isfinite(value) or value < 0 for value in initial_concentrations_mM.values()):
        raise ValueError("Initial concentrations must be finite and nonnegative.")
    if any(not math.isfinite(value) for value in exchange_mmol_gdw_h.values()):
        raise ValueError("Exchange rates must be finite.")

    initial_biomass_gdw = initial_cells * dry_mass_pg_per_cell * 1e-12
    volume_l = volume_ml * 1e-3
    growth = growth_rate_per_hour
    depletion = []
    for metabolite, exchange in exchange_mmol_gdw_h.items():
        if exchange >= 0:
            continue
        # concentration[mM] * volume[L] is amount[mmol]. The required
        # biomass-time exposure is then amount / (-exchange), in gDW*h.
        required_exposure = initial_concentrations_mM[metabolite] * volume_l / -exchange
        time = (required_exposure / initial_biomass_gdw if growth == 0 else
                math.log1p(required_exposure * growth / initial_biomass_gdw) / growth)
        depletion.append((time, metabolite))
    first_depletion = min(depletion) if depletion else None
    if first_depletion and times[-1] > first_depletion[0] + 1e-12:
        raise MediumDepletion(first_depletion[1], first_depletion[0])
    try:
        exposures = [initial_biomass_gdw * (time if growth == 0 else math.expm1(growth * time) / growth)
                     for time in times]
        cells = [initial_cells * math.exp(growth * time) for time in times]
    except OverflowError as error:
        raise ValueError("Requested growth horizon exceeds the numerical range.") from error
    concentrations = {
        metabolite: [initial_concentrations_mM[metabolite] + exchange * exposure / volume_l
                     for exposure in exposures]
        for metabolite, exchange in exchange_mmol_gdw_h.items()
    }
    return {
        "times_hours": times, "cells": cells, "concentrations_mM": concentrations,
        "integrated_biomass_gdw_hours": exposures,
        "first_depletion": ({"time_hours": first_depletion[0], "metabolite": first_depletion[1]}
                             if first_depletion else None),
        "assumptions": ["Constant culture volume and per-cell dry mass", "Constant per-biomass exchange",
                        "Exponential growth without death, density regulation or medium replacement"],
        "validation_class": "conditional physical mass-balance baseline; not independently fitted or validated here",
    }
