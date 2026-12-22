"""Forecast extracellular nutrients from early MCF10A measurements, in mM."""
import argparse
import json
import math
from statistics import mean

METABOLITES = ("glucose", "glutamine", "lactate")


def project_exchange(times, levels, targets, growth_per_hour):
    """Fit C = intercept + per-cell exchange × integrated relative cell count."""
    if (len(times) != len(levels) or len(times) < 2 or not targets
            or not all(math.isfinite(v) for v in (*times, *levels, *targets, growth_per_hour))
            or any(t2 <= t1 for t1, t2 in zip(times, times[1:]))
            or min(targets) <= times[-1] or growth_per_hour < 0):
        raise ValueError("Supply an ordered training series and future times at nonnegative growth")
    def integrated_coordinate(t):
        age = t - times[0]
        return age if growth_per_hour == 0 else math.expm1(growth_per_hour * age) / growth_per_hour

    # The unknown cell count at the first observation is absorbed into the fitted slope.
    coords = [integrated_coordinate(t) for t in times]
    center, mean_level = mean(coords), mean(levels)
    slope = sum((x-center)*(y-mean_level) for x,y in zip(coords,levels)) / sum((x-center)**2 for x in coords)
    return [max(0., mean_level+slope*(integrated_coordinate(t)-center)) for t in targets]


def forecast_medium(feed, early, growth_per_hour, early_hours, target_hours):
    """Extrapolate a batch culture using net exchange per cell and optional substrate limitation."""
    if set(feed) != set(early) or set(feed) != set(METABOLITES):
        raise ValueError("Supply glucose, glutamine and lactate in both observations")
    if not all(math.isfinite(v) and v >= 0 for v in (*feed.values(), *early.values())):
        raise ValueError("Concentrations must be finite and nonnegative")
    if not all(math.isfinite(v) for v in (growth_per_hour, early_hours, target_hours)):
        raise ValueError("Growth and times must be finite")
    if not 0 < early_hours < target_hours or growth_per_hour < 0:
        raise ValueError("Need nonnegative growth and ordered positive times")
    late_hours = target_hours - early_hours
    time_ratio = late_hours / early_hours
    # Integrate N(t)=N0*exp(mu*t) in each observation window. N0 cancels.
    biomass_ratio = time_ratio if growth_per_hour == 0 else (
        math.exp(growth_per_hour * early_hours) * math.expm1(growth_per_hour * late_hours)
        / math.expm1(growth_per_hour * early_hours)
    )
    forecasts = {"persistence": dict(early)}
    for name, ratio in (("linear", time_ratio), ("integrated_biomass", biomass_ratio)):
        forecasts[name] = {m: max(0., early[m] + (early[m] - feed[m]) * ratio) for m in early}
    limited = dict(forecasts["integrated_biomass"])
    for m in ("glucose", "glutamine"):
        if 0 <= early[m] < feed[m]:
            # For dC/dt = -k*N(t)*C, the drop in log concentration integrates biomass.
            limited[m] = early[m] * (early[m] / feed[m]) ** biomass_ratio
    used_glucose = feed["glucose"] - early["glucose"]
    if used_glucose > 0:
        lactate_yield = (early["lactate"] - feed["lactate"]) / used_glucose
        limited["lactate"] = max(0., early["lactate"] + lactate_yield * (early["glucose"] - limited["glucose"]))
    forecasts["substrate_limited"] = limited
    return forecasts


def transfer_medium(control, treated_glucose, native_yield):
    """Transfer signed fluxes between media with matched growth and measured glucose uptake."""
    if not all(math.isfinite(v) for v in (*control.values(), treated_glucose, native_yield)):
        raise ValueError("Need finite exchange fluxes and native lactate yield")
    if max(control["glucose"], treated_glucose) >= 0 or native_yield < 0:
        raise ValueError("Glucose uptake is negative; lactate yield must be nonnegative")
    targets = {m: v for m, v in control.items() if m != "glucose"}
    scaled = {m: v * treated_glucose / control["glucose"] for m, v in targets.items()}
    predictions = {"control": targets, "glucose_scaled": scaled}
    uptake_change = control["glucose"] - treated_glucose
    for name, ratio in (("growth_native_yield", native_yield),
                        ("growth_control_yield", control["lactate"] / -control["glucose"])):
        predictions[name] = dict(targets, lactate=control["lactate"] + ratio * uptake_change)
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("feed", "early"):
        parser.add_argument("--" + argument, type=float, nargs=3, required=True,
                            metavar=("GLUCOSE", "GLUTAMINE", "LACTATE"))
    parser.add_argument("--growth-per-hour", type=float, required=True)
    parser.add_argument("--early-hours", type=float, default=24.)
    parser.add_argument("--target-hours", type=float, default=48.)
    args = parser.parse_args()
    forecast = forecast_medium(dict(zip(METABOLITES, args.feed)), dict(zip(METABOLITES, args.early)),
                               args.growth_per_hour, args.early_hours, args.target_hours)
    print(json.dumps(forecast, indent=2, allow_nan=False))
