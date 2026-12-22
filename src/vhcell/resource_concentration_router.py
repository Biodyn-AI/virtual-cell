"""Exact event-flux conversion for one explicitly identified aqueous compartment.

This unit router supplies no transport, physiological volume, demand ownership,
substrate completion law or model adapter. Pool identities must already match.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math


def _identity_text(value, label):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(label + ': explicit unambiguous identity required')


@dataclass(frozen=True)
class Pool:
    """Literal chemical identity, compartment and quantity basis; no aliases."""
    species_identity: str
    compartment: str
    quantity_basis: str

    def __post_init__(self):
        for label in ('species_identity', 'compartment', 'quantity_basis'):
            _identity_text(getattr(self, label), label)


def _exact(value, label):
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction.from_float(value)
    raise ValueError(label + ': Fraction, integer or finite nonboolean float required')


def route_event(stoichiometry, *, rate, rate_basis, aqueous_litres_per_cell,
                aqueous_compartment, target_pools, target_time_unit):
    """Return exact mol/L/target-time derivatives in the supplied target order.

    ``rate`` is a nonnegative event extent in mol/cell/source-second. ``minute``
    multiplies by60; ``second`` multiplies by1. Volume is constant aqueous L/cell.
    Every identity is validated even at zero rate or zero coefficient. There is
    no nucleotide aliasing, omitted product, compartment transport or basis
    conversion. Numerical floats mean their exact represented binary values.
    """
    if rate_basis != 'mol/cell/source-second':
        raise ValueError('Explicit mol/cell/source-second rate basis required')
    if target_time_unit not in ('second', 'minute'):
        raise ValueError('Explicit target time unit must be second or minute')
    _identity_text(aqueous_compartment, 'aqueous_compartment')
    extent = _exact(rate, 'rate')
    volume = _exact(aqueous_litres_per_cell, 'aqueous_litres_per_cell')
    if extent < 0 or volume <= 0:
        raise ValueError('Nonnegative event rate and strictly positive volume required')
    if not isinstance(stoichiometry, Mapping) or not stoichiometry:
        raise ValueError('Nonempty explicit signed event stoichiometry required')
    if type(target_pools) not in (tuple, list) or not target_pools:
        raise ValueError('Nonempty explicit target-pool order required')
    if any(type(pool) is not Pool for pool in target_pools):
        raise ValueError('Target pools require complete Pool identities')
    if len(set(target_pools)) != len(target_pools):
        raise ValueError('Duplicate target pool is ambiguous')
    if any(pool.compartment != aqueous_compartment for pool in target_pools):
        raise ValueError('Target pool and aqueous-volume compartments must match')
    coefficients = {}
    for pool, coefficient in stoichiometry.items():
        if type(pool) is not Pool or pool.compartment != aqueous_compartment:
            raise ValueError('Source resource and aqueous-volume compartments must match')
        if pool not in target_pools:
            raise ValueError('Missing exact target species/compartment/quantity identity')
        coefficients[pool] = _exact(coefficient, 'stoichiometric coefficient')
    seconds = 60 if target_time_unit == 'minute' else 1
    factor = extent*seconds/volume
    return tuple(coefficients.get(pool, Fraction())*factor for pool in target_pools)
