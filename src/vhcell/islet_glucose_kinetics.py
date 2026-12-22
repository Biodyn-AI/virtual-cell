"""Published local glucose-response kinetics for normally oxygenated human islets.

The secretion terms follow the implemented rates in Buchwald et al. (2025),
doi:10.1152/ajpendo.00307.2025, equations 5–7. The separate oxygen demand
law follows Buchwald (2011), doi:10.1186/1742-4682-8-20, equation 4.
"""

from collections.abc import Sequence
from math import exp, isfinite


def _concentration(value: float) -> float:
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError("Glucose concentration must be finite and nonnegative")
    return value


def _hill(value: float, midpoint: float, exponent: float) -> float:
    # Form the smaller ratio before taking a power to preserve both saturated limits.
    if value >= midpoint:
        return 1 / (1 + (midpoint / value) ** exponent)
    ratio = (value / midpoint) ** exponent
    return ratio / (1 + ratio)


def glucose_oxygen_demand_ratio(basal_glucose_mm: float, stimulus_glucose_mm: float) -> float:
    """Return steady stimulated/basal oxygen demand at fixed oxygen availability."""
    basal = _hill(_concentration(basal_glucose_mm), 7.0, 2.5)
    stimulated = _hill(_concentration(stimulus_glucose_mm), 7.0, 2.5)
    return (1 + stimulated) / (1 + basal)


def local_insulin_production(glucose_mm: float, rise_mm_per_minute: float) -> tuple[float, float]:
    """Return instantaneous first- and second-phase production, in mol m⁻³ s⁻¹."""
    glucose = _concentration(glucose_mm)
    rise = float(rise_mm_per_minute)
    if not isfinite(rise):
        raise ValueError("Glucose rate of change must be finite")
    activation = _hill(glucose, 5.0, 1.5)
    modulation = 3 * activation * (1 - activation) * (1 - _hill(glucose, 15.0, 3.0))
    pulse = 9.0e-5 * _hill(max(0.0, rise), 1.35, 2.0) * modulation
    sustained = 1.8e-5 * _hill(glucose, 7.9, 3.2)
    return pulse, sustained


def simulate_glucose_step_release(
    basal_glucose_mm: float,
    stimulus_glucose_mm: float,
    minutes: Sequence[float],
    *,
    transition_seconds: float = 200.0,
) -> list[tuple[float, float]]:
    """Predict local efflux for each phase at times measured from a glucose step.

    Each pair contains first- and second-phase volume-normalized release rates
    in mol m⁻³ s⁻¹. The local compartment begins at basal equilibrium and empties
    at 0.003 s⁻¹. The default cubic transition takes 200 seconds from low to
    high, approximating the published 100-second smoothed-step half-width.
    Local glucose and adequate oxygen are inputs to this reduced model. Delivery
    of insulin to an instrument requires the apparatus geometry and flow.
    """
    basal = _concentration(basal_glucose_mm)
    stimulus = _concentration(stimulus_glucose_mm)
    seconds = [float(t) * 60 for t in minutes]
    if any(not isfinite(t) or t < 0 for t in seconds) or any(b < a for a, b in zip(seconds, seconds[1:])):
        raise ValueError("Measurement times must be finite, nonnegative and increasing")
    duration = float(transition_seconds)
    if not isfinite(duration) or duration <= 0:
        raise ValueError("Glucose transition duration must be finite and positive")

    initial = local_insulin_production(basal, 0)
    final = local_insulin_production(stimulus, 0)
    if not seconds or basal == stimulus:
        return [initial] * len(seconds)

    # A fixed integration mesh makes predictions independent of the requested sample times.
    intervals = 800
    width = duration / intervals
    decay = exp(-0.003 * width)
    states = [initial]
    production = []
    for index in range(intervals):
        fraction = (index + 0.5) / intervals
        glucose = basal + (stimulus - basal) * fraction**2 * (3 - 2 * fraction)
        rise = (stimulus - basal) * 360 * fraction * (1 - fraction) / duration
        rates = local_insulin_production(glucose, rise)
        production.append(rates)
        previous = states[-1]
        states.append(tuple(x + (last - x) * decay for x, last in zip(rates, previous)))

    predictions = []
    for t in seconds:
        index = min(int(t / width), intervals)
        elapsed = t - index * width
        rates = final if index == intervals else production[index]
        retention = exp(-0.003 * elapsed)
        predictions.append(tuple(x + (last - x) * retention for x, last in zip(rates, states[index])))
    return predictions
