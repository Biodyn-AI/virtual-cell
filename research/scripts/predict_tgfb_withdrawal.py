"""Predict the reversibility of a sustained MCF10A TGFβ RNA response."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def measured_response(initial_log2, days_off, half_days):
    """Return the log2 response as a measured abundance relaxes towards vehicle."""
    if not math.isfinite(initial_log2) or not math.isfinite(days_off) or days_off < 0 or not half_days > 0:
        raise ValueError("Expected a finite starting response and a positive relaxation time")
    if days_off == 0 or math.isinf(half_days):
        return initial_log2
    # Work in log space for strongly induced or repressed starting measurements.
    log_fraction = -math.log(2) * days_off / half_days
    if log_fraction == 0.:
        return initial_log2
    terms = [math.log(-math.expm1(log_fraction)), initial_log2 * math.log(2) + log_fraction]
    peak = max(terms)
    return (peak + math.log(sum(math.exp(t - peak) for t in terms))) / math.log(2)


def production_response(gain, days_on, days_off, rna_half_days, memory_days):
    """Solve first-order RNA turnover with an exponentially relaxing production input."""
    if not all(math.isfinite(v) for v in (gain, days_on, days_off, rna_half_days)):
        raise ValueError("Nonfinite response parameters")
    if gain <= -1 or min(days_on, days_off) < 0 or rna_half_days <= 0 or not memory_days >= 0:
        raise ValueError("Unphysical gain or time")
    k = math.log(2) / rna_half_days
    residual = -math.expm1(-k * days_on) * math.exp(-k * days_off)
    if memory_days:
        release = math.log(2) / memory_days
        difference = abs(k - release)
        integral = days_off if difference == 0 else -math.expm1(-difference * days_off) / difference
        residual += k * math.exp(-min(k, release) * days_off) * integral
    return math.log1p(gain * residual) / math.log(2)


def production_parameters(results_dir):
    """Reconstruct the augmented gains, omitting the entire Johnson study from training."""
    fit = read_json(results_dir / "tgfb_lab_consensus_fit.json.gz")
    augmented = read_json(results_dir / "tgfb_rna_amplitude_forecast.json.gz")
    additional = augmented["by_Grenoble_pM"]["160"]["new_donor_log_multipliers"]
    params = {}
    for gene, historical in fit["per_lab_log_multiplier"].items():
        studies = [v for lab, v in historical.items() if lab != "GSE145850"]
        studies.extend(additional[gene].values())
        gain = 2 ** median([0., 0., *studies]) - 1 if len(studies) >= 3 else 0.
        params[gene] = gain, fit["half_minutes"][gene] / 1440
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days-on", type=float, required=True)
    parser.add_argument("--days-off", type=float, nargs="+", required=True)
    parser.add_argument("--memory-days", type=float, help="Defaults to half the induction duration")
    parser.add_argument("--initial-log2", type=float, help="Observed treatment/vehicle log2 RNA at removal")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    memory = args.days_on / 2 if args.memory_days is None else args.memory_days
    if not math.isfinite(args.days_on) or args.days_on < 0:
        parser.error("--days-on must be finite and nonnegative")
    if args.initial_log2 is None:
        parameters = production_parameters(args.results_dir)
        predictions = {t: {g: production_response(gain, args.days_on, t, half, memory)
                           for g, (gain, half) in parameters.items()} for t in args.days_off}
    else:
        predictions = {t: measured_response(args.initial_log2, t, memory) for t in args.days_off}
    print(json.dumps(predictions, indent=2, allow_nan=False))
