"""Rebuild the multimodal benchmark summary from its scored experiments."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean


def comparison(modality, endpoint, evidence, units, scores, methods, source, metric="MAE"):
    selected = {m: scores[m] for m in methods}
    lower, upper = {"MAE": (0, math.inf), "MCC": (-1, 1), "average_precision": (0, 1)}[metric]
    if not all(math.isfinite(v) and lower <= v <= upper for v in selected.values()):
        raise ValueError(f"Invalid {metric} in {source}")
    return dict(modality=modality, endpoint=endpoint, evidence=evidence, units=units, metric=metric,
                better="lower" if metric == "MAE" else "higher", scores=selected, source=source)


def scorecard(directory):
    rows = []

    def file(name):
        path = directory / name
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
            return json.load(stream)

    def add(modality, task, inputs, units, scores, methods, name, metric="MAE"):
        rows.append(comparison(modality, task, inputs, units, scores, methods, name, metric))

    name = "tgfb_withdrawal.json.gz"
    release = file(name)
    for lab, section in (("Jain", release["primary"]["Jain"]),
                         ("Johnson", release["sensitivity"]["Johnson_available_seed"])):
        add("RNA", f"{lab} TGFβ withdrawal", "Measured RNA at removal", "log2",
            section["measured_start"]["MAE"], ("untreated", "persistence", "duration_memory"), name)
        add("RNA", f"{lab} TGFβ withdrawal", "Treatment history and external gene parameters", "log2",
            section["treatment_only"]["MAE"], ("untreated", "continued", "abrupt", "duration_memory"), name)
    name = "tgfb_native_washout_scores.json"
    for lab, scores in file(name)["studies"].items():
        add("RNA", f"{lab} native recovery", "Clocks with both metabolic reserves above threshold", "log2",
            scores["jointly_funded_clocks"], ("untreated", "abrupt", "duration_memory"), name)
    name = "native_withdrawal_anchor.json"
    for lab, scores in file(name).items():
        add("RNA", f"{lab} calibrated native recovery", "Measured start on the assayed native genes at funded clocks", "log2",
            scores["funded_clocks"], ("untreated", "persistence", "measured_two_day", "native_abrupt", "with_native_change"), name)
    name = "count_shrinkage_withdrawal_scores.json.gz"
    for ligand, scores in file(name)["equal_line_clock_mae"]["transcriptome_floor10_seedA"].items():
        add("RNA", f"Four additional lines after {ligand} removal", "Measured start, line held out", "log2",
            scores, ("untreated", "half_amplitude", "other_lines_raw", "other_lines_count_aware"), name)
    name = "akt_protein_multitask.json"
    add("Protein", "Phospho-AKT across EGF doses and times", "Measured one dose series and one time series",
        "normalized fluorescence", file(name)["folds"]["1ng_10min"]["MAE"],
        ("no_change", "dose_persistence", "time_persistence", "native", "separable"), name)
    name = "egfr_protein_multitask.json"
    add("Protein", "Receptor phosphorylation across EGF doses", "One positive dose in recipient assay", "log2",
        file(name)["thresholds"]["60"]["mean_MAE"], ("no_change", "donor", "target_anchor", "anchored_offset", "capped_ramp"), name)
    name = "erk_protein_multitask_scored.json"
    add("Protein", "Four-minute phospho-ERK dose response", "Native versus one-dose conditional forecasts", "log2",
        file(name)["scores"]["AScore19_pooled"]["mean_MAE"],
        ("no_change", "native_published_1x", "anchor_persistence", "capped_ramp"), name)
    name = "nuclear_protein_multitask.json"
    add("Protein", "Six nuclear protein responses", "One experimental day held out", "log2",
        file(name)["panels"]["all_six"], ("no_change", "matched_donors", "smoothed_donors"), name)
    name = "absolute_protein_multitask.json"
    add("Protein", "Seven absolute protein pools", "No receiving-study measurements; reported-peptide sensitivity",
        "log2 copies", file(name)["mean_absolute_log2"], ("native", "donor", "condition_corrected", "compromise"), name)
    name = "mcf10a_metabolic_multitask.json.gz"
    media = file(name)
    concentration = dict(media["concentration_mae_across_six_endpoints"])
    concentration["early_counts"] = mean(v["early_counts"]["mae"] for v in media["growth_sensitivity"].values())
    add("Metabolism", "Brodsky 48-hour external nutrients", "0–24 h medium and early cell counts", "mM",
        concentration, ("persistence", "linear", "early_counts"), name)
    name = "huijer_metabolic_multitask.json.gz"
    add("Metabolism", "Huijer external metabolites", "Early medium trajectory and growth estimate", "mM",
        {k: v["mae_mM"] for k, v in file(name)["equal_analyte_scores"].items()},
        ("persistence", "linear", "integrated_biomass"), name)
    name = "mcf10a_metabolic_multitask_tracers.json.gz"
    matched_name = "multitask_matched_baselines.json"
    paired = file(matched_name)
    for medium, records in file(name)["table"]["glucose"].items():
        tracer = {k: v["mae"] for k, v in records["scores"].items()}
        tracer["opposite_medium"] = paired["glucose_tracer"][medium]["all_five"]["mae"]
        add("Metabolism", f"Glucose tracer in {medium}", "Enrichment only for direct rule; opposite-medium measurements for transfer",
            "label fraction", tracer, ("half_labeled", "direct", "opposite_medium"), [name, matched_name])
    name = "phenotype_multitask_scores.json"
    imaging = file(name)["Gross_C2"]
    matched = paired["Gross_C2"]
    net_count = dict(imaging["count"]["HGF"]["equal_group_MAE"])
    net_count["ERK_scaled_EGF"] = matched["count"]["equal_inputs"]["equal_group_MAE"]["scaled_EGF"]
    edu = dict(imaging["EdU"]["HGF"]["MAE_by_group"]["48"])
    edu["ERK_scaled_EGF"] = matched["EdU"]["equal_inputs"]["MAE_by_group"]["48"]["scaled_EGF"]
    add("Phenotype", "HGF net cell count", "Native model with observation slope calibrated on EGF", "log2",
        net_count, ("no_change", "direct_EGF", "native_nominal", "native_pERK", "ERK_scaled_EGF"), [name, matched_name])
    add("Phenotype", "HGF 48-hour EdU-positive fraction", "EGF-calibrated prediction", "fraction",
        edu, ("no_change", "direct_EGF", "native_nominal", "native_pERK", "ERK_scaled_EGF"), [name, matched_name])
    name = "spatial_phenotype_multitask_scores.json.gz"
    add("Phenotype", "McLean second-neighbor spacing", "Three same-plate ligand contrasts", "log2",
        file(name)["scores"]["raw"]["baseline_adjusted"]["same_plate"]["equal_group_MAE"],
        ("no_change", "direct_EGF", "density_only", "density_and_arrangement"), name)
    name = "contact_phenotype_multitask_scores.json"
    add("Phenotype", "Peripheral versus interior BrdU gap", "Same-study calibration and antibody comparison",
        "percentage points", file(name)["mean_absolute_error_pp"], ("no_spatial_gap", "unchanged_gap", "contact_gate"), name)
    pilot_name = "mcf10a_metabolic_essentiality_multitask.json.gz"
    pilot = file(pilot_name)
    pilot_scores = dict(pilot["metrics"]["both_models_and_reference"]["metrics"]["twofold"])
    pilot_scores.update({key: fit["metrics"] for key, fit in pilot["donor_calibration"].items()})
    replication_name = "mcf10a_metabolic_essentiality_replication.json.gz"
    replication = file(replication_name)["metrics"]["common"]["FDR"]
    for name, task, inputs, records in (
        (pilot_name, "35-day gene depletion", "1,460 metabolic genes, two donor cell lines", pilot_scores),
        (replication_name, "28-day gene depletion", "1,457 common genes, new lab and library, frozen forecasts", replication),
    ):
        methods = ["no_dependency", "human2", "context", "two_cell_transfer", "donor_only", "donor_plus_flux_balance"]
        if "35_day_MCF10A" in records:
            methods.append("35_day_MCF10A")
        for metric in ("average_precision", "MCC"):
            add("Genetic fitness", task, inputs, "dimensionless", {m: records[m][metric] for m in methods}, methods, name, metric)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = scorecard(args.results_dir)
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
    else:
        for row in rows:
            scores = ", ".join(f"{k} {v:.4f}" for k, v in row["scores"].items())
            print(f"{row['endpoint']} ({row['metric']}, {row['units']}, {row['better']} is better, {row['evidence']})  {scores}")
