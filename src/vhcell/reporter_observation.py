"""Calibrated reporter maps, separate from nucleotide pools and kinase activity.

The two-state optical mixture follows DeCuzzi et al. (2026), equations 1–4.
Its endpoint brightnesses must include the actual channel gains/exposures and
background correction. It is not an automatic calibration for red FRET.
Phosphorylation endpoints follow DeCuzzi et al. (2025), sections 3.4–3.5.
No measured calibration constants, binding constants or biological defaults
are supplied here. These pure maps never read or interpret a workbook.
"""
from dataclasses import dataclass
import math


def _finite(value):
    """Reject booleans and implicit text conversions at the measurement boundary."""
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('A finite numerical scalar is required.')
    return float(value)


def _fraction(value):
    value=_finite(value)
    if not 0 <= value <= 1:
        raise ValueError('Fraction outside [0,1]; values are never clipped.')
    return value


def _reference(value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('Explicit calibration provenance/definition is required.')


@dataclass(frozen=True)
class OpticalCalibration:
    """Two calibrated state brightnesses in each of two optical channels.

    For PercevalHR's published two-state observation layer, zero denotes the
    ADP-bound state and one the ATP-bound state. This is an optical mixture,
    not a claim that a two-state nucleotide-binding mechanism is complete.
    """
    long_zero: float
    long_one: float
    short_zero: float
    short_one: float
    provenance: str

    def __post_init__(self):
        _reference(self.provenance)
        coefficients=[_finite(value) for value in self.coefficients()]
        if min(coefficients[:2]) < 0 or min(coefficients[2:]) <= 0:
            raise ValueError('Nonnegative numerator and positive denominator brightnesses required.')
        long_zero,long_one,short_zero,short_one=self.scaled()
        if short_zero <= 0 or short_one <= 0 or long_one*short_zero-long_zero*short_one == 0:
            raise ValueError('Singular or unrepresentable optical calibration.')
        endpoints=(_finite(long_zero/short_zero),_finite(long_one/short_one))
        if endpoints[0] == endpoints[1]:
            raise ValueError('Optical endpoints collapse at floating-point precision.')

    def coefficients(self):
        return self.long_zero,self.long_one,self.short_zero,self.short_one

    def scaled(self):
        # A common scale cancels from the ratio and avoids brightness products
        # overflowing when checking optical identifiability.
        scale=max(self.coefficients())
        return tuple(value/scale for value in self.coefficients())


def optical_ratio(fraction,calibration):
    """Instantaneous long/short intensity ratio for a declared state fraction."""
    fraction=_fraction(fraction)
    long_zero,long_one,short_zero,short_one=calibration.scaled()
    ratio=((1-fraction)*long_zero+fraction*long_one)/((1-fraction)*short_zero+fraction*short_one)
    return _finite(ratio)


def optical_fraction(ratio,calibration,*,observable):
    """Invert an instantaneous calibrated ratio, without clipping measurement noise.

    A time/window average must instead be predicted by applying the forward
    map at each time and reproducing the actual averaging procedure.
    """
    if observable != 'instantaneous_optical_ratio':
        raise ValueError('Only an instantaneous optical ratio can be inverted here.')
    ratio=_finite(ratio)
    endpoints=(optical_ratio(0.0,calibration),optical_ratio(1.0,calibration))
    if not min(endpoints) <= ratio <= max(endpoints):
        raise ValueError('Optical ratio outside the calibrated range.')
    if ratio == endpoints[0]: return 0.0
    if ratio == endpoints[1]: return 1.0
    long_zero,long_one,short_zero,short_one=calibration.scaled()
    # Rescale the equation for a large ratio to avoid ratio*brightness overflow.
    if ratio > 1:
        numerator=short_zero-long_zero/ratio
        denominator=(long_one-long_zero)/ratio-(short_one-short_zero)
    else:
        numerator=ratio*short_zero-long_zero
        denominator=long_one-long_zero-ratio*(short_one-short_zero)
    if denominator == 0: raise ValueError('Singular optical inverse.')
    return _fraction(numerator/denominator)


@dataclass(frozen=True)
class PhosphorylationCalibration:
    """Phos-tag-calibrated Ef_A endpoints, not raw red FRET/donor ratios."""
    unphosphorylated_signal: float
    phosphorylated_signal: float
    provenance: str

    def __post_init__(self):
        _reference(self.provenance)
        lower=_fraction(self.unphosphorylated_signal)
        upper=_fraction(self.phosphorylated_signal)
        if lower >= upper: raise ValueError('Ordered, distinct Ef_A endpoints required.')


def phosphorylation_signal(fraction,calibration):
    fraction=_fraction(fraction)
    return (1-fraction)*calibration.unphosphorylated_signal+fraction*calibration.phosphorylated_signal


def phosphorylation_fraction(signal,calibration,*,observable):
    if observable != 'calibrated_Ef_A':
        raise ValueError('A calibrated instantaneous Ef_A signal is required.')
    signal=_finite(signal)
    return _fraction((signal-calibration.unphosphorylated_signal)/
        (calibration.phosphorylated_signal-calibration.unphosphorylated_signal))


def phosphorylation_pressure(signal,calibration,*,observable,assumption):
    """Return kinase/phosphatase pressure under first-order equilibrium only.

    This is k_P*[active kinase]/(k_dP*[active phosphatase]), assuming a positive
    phosphatase term. It is neither an AMPK amount nor instantaneous activity.
    Dynamic inference would require a separate reporter kinetic model.
    """
    if assumption != 'first_order_equilibrium':
        raise ValueError('The first-order equilibrium assumption must be explicit.')
    fraction=phosphorylation_fraction(signal,calibration,observable=observable)
    if fraction == 1: raise ValueError('Saturated reporter has no finite pressure inverse.')
    return fraction/(1-fraction)


@dataclass(frozen=True)
class HillCalibration:
    """An empirical response curve at a declared pH/Mg calibration context.

    The caller defines what was normalized. This curve is kept distinct from
    optical ratios, reporter occupancy and competitive nucleotide binding.
    Missing nuisance evidence permits conditional forward exploration only.
    """
    half_ratio: float
    exponent: float
    free_magnesium_mM: float | None
    ph_control: str
    response_definition: str
    provenance: str

    def __post_init__(self):
        for value in (self.half_ratio,self.exponent):
            if _finite(value) <= 0: raise ValueError('Positive Hill parameters required.')
        if self.free_magnesium_mM is not None and _finite(self.free_magnesium_mM) <= 0:
            raise ValueError('Positive free magnesium concentration required.')
        if self.ph_control not in ('measured_correction','verified_constant','conditional_assumption','unknown'):
            raise ValueError('Declare the pH control policy explicitly.')
        _reference(self.response_definition);_reference(self.provenance)


def empirical_response(ratio,calibration):
    """Conditional empirical forward response; no physical calibration is inferred."""
    ratio=_finite(ratio)
    if ratio < 0: raise ValueError('Nonnegative calibrated nucleotide ratio required.')
    if ratio == 0: return 0.0
    log_odds=calibration.exponent*(math.log(ratio)-math.log(calibration.half_ratio))
    # Stable logistic evaluation also exposes endpoint saturation explicitly.
    if log_odds >= 0: return 1/(1+math.exp(-log_odds))
    odds=math.exp(log_odds)
    return odds/(1+odds)


def empirical_ratio(response,calibration,*,observable):
    """Invert only a matched normalized response with pH and free-Mg evidence."""
    if observable != 'instantaneous_normalized_response':
        raise ValueError('An instantaneous, explicitly defined normalized response is required.')
    if calibration.free_magnesium_mM is None or calibration.ph_control not in ('measured_correction','verified_constant'):
        raise ValueError('Physical inversion needs supported pH control and matched free magnesium.')
    response=_fraction(response)
    if response == 1: raise ValueError('Saturation has no finite nucleotide-ratio inverse.')
    if response == 0: return 0.0
    log_ratio=math.log(calibration.half_ratio)+(math.log(response)-math.log1p(-response))/calibration.exponent
    try: ratio=_finite(math.exp(log_ratio))
    except OverflowError as error: raise ValueError('Nucleotide-ratio inverse is unrepresentable.') from error
    if ratio == 0: raise ValueError('Positive nucleotide-ratio inverse is unrepresentable.')
    return ratio
