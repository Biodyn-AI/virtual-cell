"""Oxygen consumption forecasts for human donor islets during glucose and oligomycin challenges."""

from collections.abc import Sequence
from itertools import combinations
from math import isfinite
from statistics import mean, median


def predict_glucose_oxygen(basal_ocr: Sequence[float], ocr_44: float, ocr_52: float) -> float:
    """Predict oxygen uptake around minute 69 as a ratio to mean pre-glucose uptake.

    Supply two basal readings around minutes 18 and 27, or four around minutes
    1, 10, 18 and 27. The two remaining observations are taken during the same
    glucose exposure near minutes 44 and 52. All readings use the same units.
    The registered protocol uses one common clock for both acquisition sites.
    """
    basal = tuple(float(v) for v in basal_ocr)
    if len(basal) not in (2, 4):
        raise ValueError("The registered forecast requires two or four basal readings")
    first, last = float(ocr_44), float(ocr_52)
    if not all(isfinite(v) for v in (*basal, first, last)):
        raise ValueError("Every oxygen reading must be finite")
    baseline = mean(basal)
    if baseline <= 0:
        raise ValueError("Mean basal oxygen uptake must be positive")

    clock = (1.38, 9.88, 18.39, 26.89)[-len(basal):]
    basal_slope = median(
        (basal[j] - basal[i]) / (clock[j] - clock[i])
        for i, j in combinations(range(len(basal)), 2)
    )
    # Half of the basal drift continues under glucose. The stimulus-specific
    # increment then falls to 40% of its preceding value across each of two cycles.
    drift = 0.5 * basal_slope
    increment = last - first - 8.5 * drift
    return (last + 17.0 * drift + increment * 0.4 * (1.0 + 0.4)) / baseline


def predict_inhibited_islet_oxygen(
    glucose_69: float, glucose_78: float, inhibitor_95: float, inhibitor_103: float
) -> float:
    """Predict oxygen uptake near minute 120 of a glucose–oligomycin challenge.

    Supply two readings near the end of the high-glucose phase and two readings
    following oligomycin, in the same units. The output is a ratio to the mean
    of the two high-glucose readings. The historical fit used 27 human donors.
    """
    readings = tuple(float(v) for v in (glucose_69, glucose_78, inhibitor_95, inhibitor_103))
    if not all(isfinite(v) for v in readings):
        raise ValueError("The four oxygen readings must be finite")
    high = readings[0] / 2.0 + readings[1] / 2.0
    if high <= 0.0:
        raise ValueError("Mean oxygen uptake during high glucose must be positive")

    # The original ridge regression fit the later change in uptake using the
    # levels and difference of the two early inhibitor readings. Folding its
    # standardization into these coefficients gives the same forecast.
    first, second = readings[2] / high, readings[3] / high
    return 0.2099159570975062 - 1.4176372697854036 * first + 2.153543737028494 * second
