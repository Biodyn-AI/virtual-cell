"""Empirical glucose-to-potassium secretion transfer in human donor islets."""

from bisect import bisect_left
from collections.abc import Sequence
from math import isfinite, log2
from statistics import mean

# Coefficients were fitted on one laboratory at a time. Order is glucose peak,
# whole-phase mean, first-phase mean, late-phase mean, and basal drift.
_CALIBRATION = {
    "Nashville": (0.5711003805072465, (
        0.4549700923750017, 0.366087949756488, -0.1274423529950247,
        0.39165586952240056, 0.17544909038257903,
    )),
    "Vancouver": (0.5764278890084924, (
        0.3129381238335615, 0.245874836230863, 0.05788954896781924,
        0.516922379540451, 0.17136019136648342,
    )),
}


def predict_potassium_peak_log2(
    glucose_minutes: Sequence[float],
    glucose_insulin: Sequence[float],
    pre_potassium_insulin: float,
    *,
    trained_on: str,
) -> float:
    """Predict log₂(peak KCl-stimulated insulin / last pre-KCl insulin).

    Supply the high-glucose challenge trace from minute 0 (the last original
    basal reading) through minute 30, and the final resting measurement taken
    before the subsequent potassium challenge. All measurements must use the
    same units for the same donor. The source calibrations were developed on
    isolated human islets in Nashville (100 donors) and Vancouver (33 donors).
    """
    if trained_on not in _CALIBRATION:
        raise ValueError("Choose the Nashville or Vancouver training calibration")
    times = tuple(float(t) for t in glucose_minutes)
    levels = tuple(float(v) for v in glucose_insulin)
    basal = float(pre_potassium_insulin)
    if len(times) != len(levels) or not times or times[0] != 0 or times[-1] != 30:
        raise ValueError("Provide paired glucose measurements spanning minute 0 through minute 30")
    if not all(isfinite(v) for v in (*times, *levels, basal)) or basal <= 0 or levels[0] <= 0:
        raise ValueError("Measurements must be finite and both basal insulin readings must be positive")
    if any(not 0 < b - a <= 12 for a, b in zip(times, times[1:])):
        raise ValueError("Use increasing measurement times with gaps of at most 12 minutes")

    minute_levels = []
    for minute in range(1, 31):
        right = bisect_left(times, minute)
        left = right - 1
        fraction = (minute - times[left]) / (times[right] - times[left])
        minute_levels.append(levels[left] + fraction * (levels[right] - levels[left]))

    summaries = (
        max(minute_levels), mean(minute_levels), mean(minute_levels[:10]), mean(minute_levels[18:]),
    )
    if min(summaries) <= 0:
        raise ValueError("The four glucose-response summaries must be positive")
    features = (*[log2(v / basal) for v in summaries], log2(basal / levels[0]))
    intercept, coefficients = _CALIBRATION[trained_on]
    return intercept + sum(w * v for w, v in zip(coefficients, features))
