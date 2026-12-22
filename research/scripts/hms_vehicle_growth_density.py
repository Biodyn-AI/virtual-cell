"""Forecast the next count in an MCF10A culture given two earlier counts."""
import argparse
import json
import math

from hms_vehicle_growth import euler_lotka
from lfct_growth_model import araujo_cycles


def project(previous_hour, previous_count, last_hour, last_count, target_hour, rate):
    values = (previous_hour, previous_count, last_hour, last_count, target_hour, rate)
    if not all(map(math.isfinite, values)):
        raise ValueError("Counts, times and the unconstrained division rate must be finite")
    if min(previous_count, last_count, rate) <= 0 or not previous_hour < last_hour < target_hour:
        raise ValueError("Provide positive counts and rate, with a target after both observations")
    elapsed, horizon = last_hour - previous_hour, target_hour - last_hour
    # In reciprocal-count coordinates a logistic trajectory relaxes exponentially
    # to 1/K. Use units of the most recent count to keep the calculation scale-free.
    decay = math.exp(-rate * elapsed)
    saturation = (1 - decay * last_count / previous_count) / -math.expm1(-rate * elapsed)
    saturation = max(0.0, min(1.0, saturation))
    relative_density = saturation + (1 - saturation) * math.exp(-rate * horizon)
    density_forecast = last_count / relative_density
    measured_log_change = math.log(last_count / previous_count) * horizon / elapsed
    measured_forecast = last_count * math.exp(measured_log_change)
    return {
        "density_limited": density_forecast,
        "density_exponential_blend": math.sqrt(density_forecast * measured_forecast),
        "recent_exponential": measured_forecast,
        "recent_linear": max(0.0, last_count + (last_count - previous_count) * horizon / elapsed),
        "published_unconstrained": last_count * math.exp(rate * horizon),
        "persistence": last_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=float, nargs=2, metavar=("HOUR", "COUNT"), required=True)
    parser.add_argument("--last", type=float, nargs=2, metavar=("HOUR", "COUNT"), required=True)
    parser.add_argument("--target-hour", type=float, required=True)
    args = parser.parse_args()
    try:
        forecast = project(*args.previous, *args.last, args.target_hour, euler_lotka(araujo_cycles()))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(forecast, indent=2, allow_nan=False))
