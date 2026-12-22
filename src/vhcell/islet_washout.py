"""Insulin secretion 15 minutes after glucose withdrawal in a human islet perifusion assay."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from math import exp, isfinite
from statistics import mean, median


def predict_quarter_retained(basal: float, last_stimulated: float) -> float:
    """Return basal secretion plus one quarter of the last stimulated elevation."""
    if not all(map(isfinite, (basal, last_stimulated))):
        raise ValueError("Both insulin readings must be finite")
    return basal + 0.25 * (last_stimulated - basal)


def _profiles(readings):
    """Scale each donor by the five issued measurements, then rank within its laboratory."""
    profiles = []
    for row in readings:
        if len(row) != 5 or not all(map(isfinite, row)):
            raise ValueError("Supply five finite insulin readings per donor")
        scale = mean(abs(value) for value in row)
        if scale <= 0:
            raise ValueError("The mean absolute pre-issue insulin must be positive")
        basal, first, middle, last, early = (value / scale for value in row)
        plateau = median((first, middle, last))
        early_ratio = (early - basal) / max(plateau - basal, 0.15)
        profiles.append((basal, plateau, last, early_ratio, scale))
    if not profiles:
        raise ValueError("Supply at least one donor in each cohort")
    def ranks(column):
        ordered = sorted(row[column] for row in profiles)
        return [(bisect_left(ordered, row[column]) + bisect_right(ordered, row[column])) / (2 * len(ordered))
                for row in profiles]
    return profiles, list(zip(ranks(0), ranks(3), strict=True))


def predict_insulin_washout(
    calibration: Sequence[tuple[Sequence[float], float]],
    receiving: Sequence[Sequence[float]],
) -> list[float]:
    """Forecast each receiving donor's +15-minute effluent insulin rate, in its input units.

    Each row contains mean basal secretion, stimulated secretion at −10, −5 and
    zero minutes relative to glucose withdrawal, and the +5 or +6 minute washout
    reading. Interpolate the stimulated measurements if needed. Each historical
    row supplies its own observed +15-minute rate in the same units as its five
    inputs. Historical and receiving labs may use different units. Rank features
    depend on the complete group of donors submitted together for each lab.
    """
    historical, history_ranks = _profiles([row for row, _ in calibration])
    query, query_ranks = _profiles(receiving)
    outcomes = [target for _, target in calibration]
    if not all(map(isfinite, outcomes)):
        raise ValueError("Historical 15-minute insulin readings must be finite")

    # The two original fixed-width kernels used either the plateau and its early
    # response rank, or the final stimulated rate with basal and early ranks.
    forecasts = [0.0] * len(query)
    for anchor in (1, 2):
        history = []
        for profile, rank, target in zip(historical, history_ranks, outcomes, strict=True):
            elevated = profile[anchor] - profile[0]
            if elevated > 0.15:
                fraction = (target / profile[4] - profile[0]) / elevated
                history.append((fraction, rank))
        if not history:
            raise ValueError("At least one calibration donor must have a positive stimulated elevation above 0.15 normalized units per anchor")
        history.sort(key=lambda pair: pair[0])
        for i, (profile, rank) in enumerate(zip(query, query_ranks, strict=True)):
            weighted = []
            for fraction, prior in history:
                distance = (rank[1] - prior[1]) ** 2
                if anchor == 2:
                    distance = (distance + (rank[0] - prior[0]) ** 2) / 2
                weighted.append((fraction, exp(-distance / (2 * 0.12**2))))
            half = sum(weight for _, weight in weighted) / 2
            partial = 0.0
            for fraction, weight in weighted:
                partial += weight
                if partial >= half:
                    prediction = profile[0] + (profile[anchor] - profile[0]) * fraction
                    forecasts[i] += 0.5 * profile[4] * prediction
                    break
    return forecasts
