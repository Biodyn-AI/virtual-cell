"""Small physical and semantic guards for proposed model interfaces.

Passing these checks establishes dimensional/ownership consistency, not biological
validity. A coupling still needs a supported mechanism and calibration evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


def flux_to_concentration_rate(flux_mmol_gdw_h: float, *, dry_mass_pg: float,
                               volume_fl: float) -> float:
    """Convert a mass-normalized flux into a mol/L/s concentration source term.

    Dry mass and the receiving compartment's volume must be supplied explicitly;
    defaults would silently impose a particular cell context. The result does not
    include dilution, transport, or other processes consuming the same pool.
    Negative fluxes are valid and retain the model's existing sign convention.
    """
    if not all(math.isfinite(value) for value in (flux_mmol_gdw_h, dry_mass_pg, volume_fl)):
        raise ValueError("Flux, dry mass, and compartment volume must be finite.")
    if dry_mass_pg <= 0 or volume_fl <= 0:
        raise ValueError("Dry mass and compartment volume must be strictly positive.")
    dry_mass_g = dry_mass_pg * 1e-12
    volume_l = volume_fl * 1e-15
    return flux_mmol_gdw_h * 1e-3 * dry_mass_g / (3600 * volume_l)


@dataclass(frozen=True)
class PoolReference:
    """One model's intended interpretation of a proposed shared physical pool.

    Entity and compartment identifiers must already be mapped by a researcher.
    A common display name is insufficient. ``context`` identifies an experimental
    protocol as well as cell identity; ``writes`` declares state ownership.
    """

    model: str
    entity: str
    compartment: str
    context: str
    unit: str
    writes: bool
    quantity_kind: str
    fixed: bool = False

    def __post_init__(self) -> None:
        for field in ("model", "entity", "compartment", "context", "unit"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError(f"An explicit {field} is required before pool alignment.")
        if self.quantity_kind not in {"physical_amount", "physical_concentration", "effective_coordinate",
                                      "normalized_activity", "reporter_count", "phenomenological_state",
                                      "unspecified"}:
            raise ValueError("An explicit supported quantity kind is required before pool alignment.")
        if self.fixed and self.writes:
            raise ValueError("A fixed pool cannot also declare a dynamic writer.")


def audit_pool_merge(references: Iterable[PoolReference]) -> list[dict[str, str]]:
    """Report reasons a direct pool merge is unsafe; do not modify either model.

    Unit conversion must be explicit before a merge is proposed. Likewise, this
    function will not guess that related genes, proteins, modified states, or
    distinct compartments denote the same physical entity.
    """
    pools = list(references)
    if len(pools) < 2:
        raise ValueError("A pool merge needs references from at least two models.")
    issues: list[dict[str, str]] = []
    for field in ("entity", "compartment", "context", "unit", "quantity_kind"):
        if len({getattr(pool, field) for pool in pools}) != 1:
            issues.append({"code": f"{field}_mismatch",
                           "message": f"Shared-pool {field} values do not match explicitly."})
    if any(pool.quantity_kind not in {"physical_amount", "physical_concentration"} for pool in pools):
        issues.append({"code": "nonphysical_quantity",
                       "message": "Effective, normalized, reporter or unspecified coordinates require an evidenced physical observation map before a pool merge."})
    writers = [pool.model for pool in pools if pool.writes]
    if len(writers) > 1:
        issues.append({"code": "multiple_writers",
                       "message": f"A physical pool has multiple state owners: {', '.join(writers)}."})
    if not writers and not all(pool.fixed for pool in pools):
        issues.append({"code": "missing_writer", "message": "A dynamic physical pool has no state owner."})
    if any(pool.fixed for pool in pools) and not all(pool.fixed for pool in pools):
        issues.append({"code": "fixed_dynamic_conflict",
                       "message": "Replacing a fixed pool with a dynamic pool requires a model change."})
    return issues
