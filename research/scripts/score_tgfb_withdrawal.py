"""Evaluate treatment-only forecasts and conditioned recovery in two MCF10A studies."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from predict_tgfb_withdrawal import RESULTS, measured_response, production_parameters, production_response
from read_tgfb_withdrawal import jain, johnson

SOURCES = {
    "jain/nanostring_raw_data.xlsx": "f0676b52a35c5e9f94e088b09fe1f9c98d452ac8b8fa59295d764e81b844b412",
    "jain/nanostring_samples_key.xlsx": "eead68a4a1cd53c0877bd6696f5e293f0ea09e7f0876c03707c5862c6023a2d2",
    "johnson/GSE145850-GPL11154_series_matrix.txt.gz": "14f1fdf45c38de1a49eeb58eb57c40ff898948e6d177730c19705547220280af",
    "johnson/GSE145850-GPL15520_series_matrix.txt.gz": "d2cf942e77fb4943c28d90d751c9379938fc79a8070d3af7cd23b3f7a250438f",
    "johnson/GSE145850_Rep2_FPKM.txt.gz": "311d6b7150bcbe84100e5646943b0e1dfed524aee94f3ff3b6473cd056429c0d",
    "johnson/GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz": "030f84e3ae72ab23e6ac8308990148c5895d2af2c700249c5351609f46eda09f",
}


def score(errors):
    return mean(mean(mean(values) for values in clocks.values()) for clocks in errors.values())


def fit_decay(stages, scaled):
    grid = (.125, .25, .5, 1., 2., 4.) if scaled else (.5, 1., 2., 4., 8., 16., 32.)

    def loss(parameter):
        errors = {}
        for duration, clocks in stages.items():
            half = parameter * duration if scaled else parameter
            errors[duration] = {
                day: [abs(y - measured_response(clocks[0][g], day, half)) for g, y in genes.items()]
                for day, genes in clocks.items() if day}
        return score(errors)

    return min(grid, key=loss)


def panel(stages, genes):
    return {on: {off: {g: y for g, y in records.items() if g in genes}
                 for off, records in clocks.items()} for on, clocks in stages.items()}


def evaluate(stages, forecast, include_zero=False):
    errors, records = {}, {}
    for on, clocks in stages.items():
        records[on] = {}
        for off, genes in sorted(clocks.items()):
            if not include_zero and off == 0:
                continue
            if not genes:
                raise ValueError("Empty withdrawal panel")
            rows = {}
            for gene, y in genes.items():
                predictions = forecast(gene, on, off, clocks[0][gene])
                rows[gene] = {"observed": y, **predictions}
                for method, value in predictions.items():
                    errors.setdefault(method, {}).setdefault(on, {}).setdefault(off, []).append(abs(value-y))
            records[on][off] = rows
    return {"MAE": {m: score(e) for m, e in errors.items()},
            "clock_MAE": {m: {on: {day: mean(v) for day, v in clocks.items()} for on, clocks in e.items()}
                          for m, e in errors.items()}, "records": records}


def review(directory, results_dir):
    for name, expected in SOURCES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source file {name}")
    params = production_parameters(results_dir)
    nano, probes, tube_counts = jain(directory / "jain", ("GAPDH", "HPRT1", "PGK1"))
    nano_alternative, _, _ = jain(directory / "jain", ("GAPDH", "HPRT1"))
    rnaseq = johnson(directory / "johnson", set(params) | probes)
    stages = {"Jain": nano, "Johnson": rnaseq["interpolated"]}
    rates = {}
    for name, experiments in stages.items():
        matched = panel(experiments, probes)
        rates[name] = {"days": fit_decay(matched, False), "fraction": fit_decay(matched, True)}

    def treatments(gene, on, off, seed):
        gain, half = params[gene]
        return {"untreated": 0., "continued": production_response(gain, on, off, half, float("inf")),
                "abrupt": production_response(gain, on, off, half, 0.),
                "duration_memory": production_response(gain, on, off, half, on/2)}

    def study(experiments, donor):
        def conditioned(gene, on, off, seed):
            return {"untreated": 0., "persistence": seed, "duration_memory": measured_response(seed, off, on/2),
                    "other_study_days": measured_response(seed, off, rates[donor]["days"]),
                    "other_study_scaled": measured_response(seed, off, rates[donor]["fraction"] * on)}
        enrolled = panel(experiments, params)
        return {"treatment_only": evaluate(enrolled, treatments),
                "induction": evaluate({on: {0: c[0]} for on, c in enrolled.items()}, treatments, True),
                "measured_start": evaluate(panel(experiments, probes), conditioned)}

    comparisons = {"Jain": study(nano, "Johnson"), "Johnson": study(stages["Johnson"], "Jain")}
    # In a live forecast the final untreated culture is unavailable at removal.
    # Use only the earlier vehicle to seed the model, retaining the primary
    # time-matched/interpolated controls for later scoring.
    available_at_removal = {on: {**clocks, 0: rnaseq["day2"][on][0]}
                            for on, clocks in stages["Johnson"].items()}
    sensitivities = {"Johnson_available_seed": study(available_at_removal, "Jain"),
                     "Jain_two_controls": study(nano_alternative, "Johnson"),
                     **{f"Johnson_{ref}": study(rnaseq[ref], "Jain") for ref in ("day2", "day20")}}
    return {"primary": comparisons, "sensitivity": sensitivities, "donor_fitted_half_lives": rates,
            "Jain_cultures": tube_counts, "source_sha256": SOURCES,
            "removed_from_production_training": "GSE145850", "units": "absolute log2 expression change error"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--results-dir", type=Path, default=RESULTS)
    args = cli.parse_args()
    report = review(args.sources, args.results_dir)
    args.output.write_bytes(gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(), mtime=0))
    for name, tasks in report["primary"].items():
        print(name, {task: scorecard["MAE"] for task, scorecard in tasks.items()})
