"""Exact scalar bounds, conditional on caller-proved source and domain facts.

This module reads no source, initializer or trajectory. It neither authenticates
parameters nor proves a full network has a nonnegative, global solution. Float
inputs mean their actual binary values, rather than rounded decimal literals.
"""

from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class BirthComparisonBounds:
    """Exact active-promoter, forcing, RNA and two gross amount-rate maxima."""

    A: Fraction
    B: Fraction
    M: Fraction
    TC: Fraction
    TL: Fraction


def _nonnegative(value, name):
    # Reject complex/bool/string coercions. In particular, never turn an
    # actual binary initializer into its shorter decimal spelling.
    if isinstance(value, bool):
        raise TypeError(name + " must be a Fraction, integer or finite float")
    if isinstance(value, Fraction):
        exact = value
    elif isinstance(value, int):
        exact = Fraction(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(name + " must be finite")
        exact = Fraction.from_float(value)
    else:
        raise TypeError(name + " must be a Fraction, integer or finite float")
    if exact < 0:
        raise ValueError(name + " must be nonnegative")
    return exact


def comparison_bounds(*, active0, inactive0, rna0, kon, koff, alpha, beta,
                      decay, kappa, volume, eif4e_Km):
    """Bound one caller-authenticated promoter/RNA/translation subsystem.

    Required source facts are isolated constant-rate promoter switching,
    RNA forcing a*(alpha+beta*H) with H in[0,1], sole linear RNA loss,
    and translation kappa*m*E/(Km+E). EIF4E E>=0 throughout the regular
    trajectory is an ASSUMPTION, not a fact checked by this routine. A proven
    literal-zero induction factor can be represented by effective beta=0,
    without changing its raw source coefficient. Any effective induced-term
    bound requires its own caller proof; this routine does not infer one.

    volume*1e-9 is an explicit reference amount conversion. Its units and
    time calibration belong to the caller. Return values are exact rationals;
    use outward_float64_upper separately if finite binary64 export is needed.
    """
    active0 = _nonnegative(active0, "active0")
    inactive0 = _nonnegative(inactive0, "inactive0")
    rna0 = _nonnegative(rna0, "rna0")
    kon, koff = _nonnegative(kon, "kon"), _nonnegative(koff, "koff")
    alpha, beta = _nonnegative(alpha, "alpha"), _nonnegative(beta, "beta")
    decay = _nonnegative(decay, "decay")
    kappa = _nonnegative(kappa, "kappa")
    volume = _nonnegative(volume, "volume")
    eif4e_Km = _nonnegative(eif4e_Km, "eif4e_Km")
    if kon + koff == 0 or decay == 0 or volume == 0 or eif4e_Km == 0:
        raise ValueError("Positive total switching, decay, volume and Km required")

    # The isolated promoter moves between its actual initial occupancy and
    # equilibrium; its nonzero gross forward/reverse flows remain unchanged.
    equilibrium = kon * (active0 + inactive0) / (kon + koff)
    A = max(active0, equilibrium)
    B = A * (alpha + beta)
    # Scalar linear comparison gives m(t)<=m0*exp(-d*t)+B/d*(1-exp(-d*t)).
    M = max(rna0, B / decay)
    amount_conversion = volume * Fraction(1, 10**9)
    return BirthComparisonBounds(A, B, M, amount_conversion * B,
                                 amount_conversion * kappa * M)


def outward_float64_upper(value):
    """Return the smallest finite binary64 number >= the nonnegative value.

    Positive underflow rounds upward to the smallest positive subnormal.
    Values above the largest finite float raise; infinity is never advertised
    as a finite bound. Exact Fraction comparison decides whether one upward
    step is needed after Python's nearest-rounded rational conversion.
    """
    exact = _nonnegative(value, "bound")
    try:
        upper = float(exact)
    except OverflowError as error:
        raise OverflowError("No finite binary64 upper bound exists") from error
    if not math.isfinite(upper):
        raise OverflowError("No finite binary64 upper bound exists")
    if Fraction.from_float(upper) < exact:
        upper = math.nextafter(upper, math.inf)
    if not math.isfinite(upper):
        raise OverflowError("No finite binary64 upper bound exists")
    return upper
