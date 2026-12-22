"""Exact single-event bookkeeping in explicitly supplied amount coordinates.

This is a tracked-stock feasibility calculation, not a rate, allocation,
transport, boundary-supply or physiological completion law.
"""
from collections.abc import Mapping
from fractions import Fraction
import math

from vhcell.resource_concentration_router import Pool


def _exact(value, label):
    """Finite floats denote their actual binary value, not an exact measurement."""
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction.from_float(value)
    raise ValueError(label+': Fraction, integer or finite nonboolean float required')


def transact_event(stoichiometry, *, stocks, requested_extent, amount_basis,
                   extent_basis, boundary_owners):
    """Apply one common feasible extent to a complete signed event recipe.

    Stocks and boundary changes use ``mol/cell``; extent uses ``mol-event/cell``.
    Signed coefficients mean mol species per mol event. Pool.quantity_basis is
    the chemical coordinate (e.g. free versus total), not either unit tag.
    Every recipe pool needs exactly one tracked stock or named boundary owner,
    including products and explicitly zero coefficients. Extra supplied pools
    retain explicit zero changes. Inputs are never mutated.

    The maximum tracked extent is min(stock/consumption coefficient). None
    means no finite limit from tracked consumption; it does not certify supply
    or acceptance by any boundary. Applied extent is the minimum of that limit
    and the requested extent. All coordinates use the same exact extent.
    Boundary changes have the recipe's sign: negative consumes from that
    external account, positive produces to it. They remain unproven obligations.
    """
    if amount_basis != 'mol/cell' or extent_basis != 'mol-event/cell':
        raise ValueError('Explicit mol/cell amounts and mol-event/cell extent required')
    extent = _exact(requested_extent, 'requested_extent')
    if extent < 0:
        raise ValueError('Nonnegative requested extent required')
    if not isinstance(stoichiometry, Mapping) or not stoichiometry:
        raise ValueError('Nonempty explicit signed recipe required')
    if not isinstance(stocks, Mapping) or not isinstance(boundary_owners, Mapping):
        raise ValueError('Explicit stock and boundary-owner mappings required')
    coefficients = {}
    for pool, value in stoichiometry.items():
        if type(pool) is not Pool:
            raise ValueError('Recipe requires complete literal Pool identities')
        coefficients[pool] = _exact(value, 'stoichiometric coefficient')
    amounts = {}
    for pool, value in stocks.items():
        if type(pool) is not Pool:
            raise ValueError('Stocks require complete literal Pool identities')
        amount = _exact(value, 'stock amount')
        if amount < 0:
            raise ValueError('Nonnegative stock amount required')
        amounts[pool] = amount
    owners = {}
    for pool, owner in boundary_owners.items():
        if type(pool) is not Pool or type(owner) is not str or not owner or owner.strip() != owner:
            raise ValueError('Boundary requires a literal Pool and explicit owner identity')
        owners[pool] = owner
    if set(amounts) & set(owners):
        raise ValueError('A pool cannot have both tracked and boundary ownership')
    if set(coefficients)-set(amounts)-set(owners):
        raise ValueError('Every recipe pool, including products and zeros, needs an owner')
    maximum = None
    for pool, coefficient in coefficients.items():
        if coefficient < 0 and pool in amounts:
            bound = amounts[pool]/(-coefficient)
            maximum = bound if maximum is None else min(maximum, bound)
    applied = extent if maximum is None else min(extent, maximum)
    stock_changes = {pool: coefficients.get(pool, Fraction())*applied for pool in amounts}
    after = {pool: amount+stock_changes[pool] for pool, amount in amounts.items()}
    if any(amount < 0 for amount in after.values()):
        raise ArithmeticError('Exact common extent failed tracked-stock nonnegativity')
    boundary_changes = {pool: coefficients.get(pool, Fraction())*applied for pool in owners}
    return {'amount_basis': amount_basis, 'extent_basis': extent_basis,
        'requested_extent': extent, 'max_tracked_extent': maximum, 'applied_extent': applied,
        'shortfall_extent': extent-applied, 'limited': applied < extent,
        'stocks_after': after, 'stock_changes': stock_changes,
        'boundary_changes': boundary_changes, 'boundary_owners': owners,
        'boundary_obligations_proven': False}
