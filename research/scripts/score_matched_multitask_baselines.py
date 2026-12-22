"""Retrospective signal- and assay-matched baselines for phenotypes and isotope tracing."""
import argparse
import gzip
import json
from math import isfinite, isclose
from pathlib import Path
from statistics import mean

from phenotype_multitask import digest, gross_measurements, matched_effects, summarize_scores


def signal_scale(egf_effect, hgf_over_egf):
    if not all(isfinite(value) for value in (egf_effect, hgf_over_egf)):
        raise ValueError("Undefined ligand contrast")
    return egf_effect * hgf_over_egf


def opposite_medium(measurements, donor, recipient, analytes):
    if donor == recipient or not analytes or len(set(analytes)) != len(analytes):
        raise ValueError("A distinct donor medium and a unique analyte list are required")
    predicted = [measurements[donor][analyte] for analyte in analytes]
    observed = [measurements[recipient][analyte] for analyte in analytes]
    return {
        "analytes": list(analytes),
        "donor": donor,
        "predicted": predicted,
        "observed": observed,
        "mae": mean(abs(a - b) for a, b in zip(predicted, observed)),
    }


def review_phenotype(frozen, scored, gross, ratio):
    donor = gross_measurements(gross, "C1", {"PBS", "HGF"})
    phenotype = {}
    for target in ("count", "EdU"):
        observed = scored["Gross_C2"][target]["HGF"]["observed"]
        predicted = {}
        same_ligand = {}
        for hour, values in frozen["Gross_HGF"][target].items():
            egf_effect = values["direct_EGF"]
            predicted[hour] = {
                "no_change": 0.,
                "direct_EGF": egf_effect,
                "native_pERK": values["native_pERK"],
                "scaled_EGF": signal_scale(egf_effect, ratio),
            }
            # The first collection measured EdU only at 48 hours.
            if donor[target][hour]:
                hgf_effects = matched_effects(donor[target][hour], "HGF", target)
                same_ligand[hour] = {"measured_C1_HGF": mean(hgf_effects.values())}
        matched_hours = {hour: observed[hour] for hour in same_ligand}
        phenotype[target] = {
            "equal_inputs": summarize_scores(observed, predicted),
            "known_HGF_phenotype": summarize_scores(matched_hours, same_ligand),
        }
    return phenotype


def review_glucose_tracer(glucose):
    measurements = {
        medium: {analyte: row["measured"] for analyte, row in panel["measurements"].items()}
        for medium, panel in glucose.items()
    }
    panels = {
        "all_five": ("DHAP", "3PG", "pyruvate", "lactate", "alanine"),
        "four_native": ("DHAP", "3PG", "pyruvate", "lactate"),
        "downstream": ("pyruvate", "lactate", "alanine"),
    }
    isotope = {}
    for recipient, donor in (("control", "high_lactate"), ("high_lactate", "control")):
        isotope[recipient] = {}
        for name, analytes in panels.items():
            transferred = opposite_medium(measurements, donor, recipient, analytes)
            scores = glucose[recipient]["scores"]
            constants = {
                method: mean(scores[method]["errors"][analyte] for analyte in analytes)
                for method in ("direct", "half_labeled", "no_label")
            }
            isotope[recipient][name] = {**transferred, "enrichment_only_MAE": constants}
    return isotope


def review(results, gross):
    tracer_path = results / "mcf10a_metabolic_multitask_tracers.json.gz"
    signal_path = results / "hgf_erk_availability_fit.json.gz"
    forecast_path = results / "phenotype_multitask_forecast.json"
    scores_path = results / "phenotype_multitask_scores.json"
    with gzip.open(tracer_path, "rt") as stream:
        glucose = json.load(stream)["table"]["glucose"]
    with gzip.open(signal_path, "rt") as stream:
        signaling = json.load(stream)
    frozen = json.loads(forecast_path.read_text())
    scored = json.loads(scores_path.read_text())
    if digest(forecast_path) != scored["forecast_sha256"]:
        raise ValueError("Quantitative phenotype scores differ from the archived prediction")
    if digest(gross) != frozen["source_sha256"]["workbook"]:
        raise ValueError("Gross source workbook differs from the frozen forecast input")
    ratio = signaling["relative_stimulated_excess"]
    reconstructed = (signaling["hgf_fold"] - 1) / (signaling["egf_fold"] - 1)
    if not isclose(ratio, reconstructed, rel_tol=0., abs_tol=1e-12):
        raise ValueError("Upstream signal calibration failed independent reconstruction")
    files = (tracer_path, signal_path, forecast_path, scores_path)
    input_sha256 = {path.name: digest(path) for path in files}
    input_sha256["Gross_workbook"] = digest(gross)
    return {
        "early_HGF_EGF_ERK_excess_ratio": ratio,
        "Gross_C2": review_phenotype(frozen, scored, gross, ratio),
        "glucose_tracer": review_glucose_tracer(glucose),
        "input_sha256": input_sha256,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("gross", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.results, args.gross), sort_keys=True, indent=2, allow_nan=False))
