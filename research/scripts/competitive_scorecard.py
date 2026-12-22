"""Compare saved benchmark estimates under matched prediction-time information."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from competitive_scorecard_feng30 import add_rows as add_feng
from competitive_scorecard_turin_direct30 import add_rows as add_turin_direct
from competitive_scorecard_direct_reserve30 import add_rows as add_direct_reserve
from competitive_scorecard_h130 import add_rows as add_h1
from competitive_scorecard_recurrence30 import add_rows as add_recurrence
from competitive_scorecard_wtc_sampling30 import add_rows as add_sampling
from competitive_scorecard_wtc_states30 import add_rows as add_states


def compare(metric, model_score, comparators):
    """Report signed gain over the strongest listed alternative in the metric's own units."""
    limits = {"MAE": (0, math.inf), "ROC AUC": (0, 1), "F1": (0, 1), "Historical aggregate": (0, 1),
              "Matched correlation advantage": (-2, 2), "Perturbation discrimination score": (0, 1)}
    lower, upper = limits[metric]
    if not comparators or not all(math.isfinite(v) and lower <= v <= upper
                                  for v in (model_score, *comparators.values())):
        raise ValueError(f"Invalid or missing {metric} scores")
    best = (min if metric == "MAE" else max)(comparators, key=comparators.get)
    diff = model_score - comparators[best]
    return {"best_comparator": best, "gain": -diff if metric == "MAE" else diff}


def build(directory):
    hashes, rows = {}, []

    def load(name):
        contents = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(contents).hexdigest()
        return json.loads(gzip.decompress(contents) if name.endswith(".gz") else contents)

    def add(task_id, endpoint, units, scores, model, population, inputs, fit, evaluation,
            sources, metric="MAE"):
        comparators = {k: v for k, v in scores.items() if k != model}
        row = dict(id=task_id, endpoint=endpoint, metric=metric, units=units, model=model,
                   model_score=scores[model], comparators=comparators, population=population,
                   recipient_inputs=inputs, fit=fit, evaluation=evaluation, source=sources,
                   **compare(metric, scores[model], comparators))
        rows.append(row)
        return row

    pooling_file, original_file = "acute_signal_pooling.json.gz", "acute_signal_transfer_scores.json"
    pooled, original = load(pooling_file), load(original_file)["summary"]
    for assay in ("ELISA", "microscopy"):
        target = pooled[assay]["summary"]["MCF10A"]
        baseline = original[assay]["MCF10A"]["de_novo"]
        if baseline["observations"] != target["observations"]:
            raise ValueError(f"Mismatched MCF10A assay sample sizes for {assay}")
        inputs = "Ligand, dose, clock, subtype and basal receptor/kinase abundances and assay signal."
        add("signal_" + assay.lower(), f"MCF10A stimulated ERK/AKT, {assay}", "log2 fold",
            {**baseline["MAE"], **target["MAE"]}, "donor_chosen",
            {"conditions": target["observations"]}, inputs,
            "Basal feature selection and dose/time pooling fit to the other cell lines.",
            "Held receiving line within Niepel's study. Pooling was developed after the original benchmark.",
            [original_file, pooling_file])
        native = original[assay]["native_coverage"]
        add("native_signal_" + assay.lower(), f"MCF10A ERK/AKT, seven native ligands, {assay}",
            "log2 fold", native["MAE"], "native", {"conditions": native["observations"]},
            inputs, "Existing MCF10A kinetic model. Empirical alternatives trained on other lines.",
            "Held stimulated measurements in this comparison. Original SPARCED work used MCF10A ELISA averages.",
            [original_file])

    for window, name, model in (
        ("8_24h", "late_reporter_transfer_scores.json", "calibrated_donor_gap"),
        ("26_44h", "late_reporter_horizon_scores.json", "past_selected"),
    ):
        record = load(name)
        first = window == "8_24h"
        add("reporter_" + window, "Stern ERK/AKT reporter, " + ("8.5–24 h" if first else "26–44 h"),
            "log2 fold", record["MAE"], model, {"marker_clock_pairs": len(record["rows"])},
            "Complete prior acquisition and receiving high-dose series, low-dose history through "
            + ("6 h." if first else "24 h."),
            "Calibrated on 3/4/6 h receiving values." if first else
            "Each marker's method selected at 8.5–24 h and updated with the 24 h observation.",
            "Chronologically held low-dose observations from one acquisition. The horizons share cells.",
            [name])

    pulse_name = "withdrawal_pulse_transfer.json.gz"
    studies = load(pulse_name)["studies"]
    for case, study, panel in (("johnson_all", "Johnson", "all"),
                               ("johnson_unscored", "Johnson", "previously_unscored"),
                               ("johnson_native", "Johnson", "native"), ("jain_all", "Jain", "all")):
        target = studies[study]
        scores = dict(target["groups"]["recovery"][panel]["frozen"])
        evaluation = "Exposure protocols and some genes previously assessed. Johnson and Jain share investigators."
        if panel == "native":
            scores.update(target["matched_native_mae"])
            evaluation = "Historical native-gene panel replayed at matched recovery clocks."
        elif panel == "previously_unscored":
            evaluation = "Newly scored genes from a known protocol. Prior Jain and Johnson withdrawal panel genes excluded."
        add(case, f"{study} MCF10A recovery RNA, {panel} genes", "log2 fold", scores, "two_pulse",
            {"genes_by_exposure_days": target["panel_counts"][panel]},
            "TGFβ exposure and removal times, no recipient RNA.",
            "Empirical amplitudes from three external sustained-induction studies.",
            evaluation, [pulse_name])

    qpcr_name = "withdrawal_order_transfer.json.gz"
    assays = load(qpcr_name)["assays"]
    for lab in ("Taube2017", "Houston2025"):
        panel = assays[lab]
        # The measured-start comparator has access to additional receiving-culture RNA.
        scores = {k: v for k, v in panel["scores"]["recovery"].items() if k != "observed_start_two_day"}
        add(lab + "_qpcr", f"{lab} MCF10A qPCR recovery from pretreatment", "log2 fold", scores,
            "regularized_choice", {"genes_by_day_off": {k: len(v) for k, v in panel["records"]["recovery"].items()}},
            "TGFβ exposure and removal times, no recipient RNA.",
            "Gene-specific order and scale selected by reciprocal transfer in Boston and Florida induction studies.",
            "Held quantitative figure measurements after selection. Receiving studies share investigators.",
            [qpcr_name])

    breast_name = "exchange_breast_external_scores.json.gz"
    breast = load(breast_name)["scores"]["0"]
    n = sum(len(v["finite_substrate"]) for v in breast["absolute_errors"].values())
    add("breast_exchange", "MCF7 and MDA-MB-231, extracellular nutrients at 48 h", "mM",
        breast["mae_mM"], "finite_substrate", {"concentrations": n}, "Initial medium and first-day nutrients and counts.",
        "Growth and exchange calibrated on each receiving condition's first day.",
        "Four previously unscored cell-line/media conditions in the earlier Brodsky study.", [breast_name])

    hek_name = "exchange_hek_external_scores.json.gz"
    hek = load(hek_name)
    n = sum(len(clocks) for arm in hek["observations"].values() for analyte in arm for clocks in analyte)
    add("hek_exchange", "HEK293 with acetate, nutrients at 168 and 192 h", "mM",
        {k: v["mean_individual_mM"] for k, v in hek["overall"].items()}, "full_mix", {"concentrations": n},
        "Early receiving concentrations and completed zero-acetate control from the same study.",
        "Mixture weights learned in external Huijer mammary cultures.",
        "Frozen forecasts in an independent laboratory, 18 analytes and three treated concentrations in duplicate.",
        [hek_name])

    division_name = "kinase_division_scores.json.gz"
    outcomes = load(division_name)["outcomes"]
    for dose, tasks in outcomes.items():
        for task, record in tasks.items():
            retrospective = task == "published"
            for key, metric in (("auc", "ROC AUC"), ("F1", "F1")):
                scores = {k: v[key] for k, v in record["scores"].items()}
                if retrospective:
                    scores["published_ensemble"] = record["published_ensemble"][key]
                row = add(f"{dose}_{task}_{key}", f"MCF10A division, {dose}, {task}", "dimensionless",
                          scores, "observer", {"cells": record["cells"], "divided": record["divided"]},
                          "Event-truncated and padded complete kinase traces." if retrospective else
                          "Only ERK/AKT recorded through 12 h in cells still observed at that landmark.",
                          "Classifier and threshold fitted using high-dose training cells.",
                          ("Held 20% high-dose test split. " if dose == "high_dose" else
                           "Separate low-dose acquisitions in the same study. ") +
                          ("Retrospective paper protocol." if retrospective else "Future division through imaging end."),
                          [division_name], metric)
                if retrospective:
                    row["gain_vs_published"] = scores["observer"] - scores["published_ensemble"]
                if key == "auc":
                    row["paired_cell_bootstrap"] = {
                        "comparator": record["strongest_rerun_baseline"],
                        "gain_95_interval": record["paired_cell_bootstrap_auc_gain_95"],
                    }
    h1_sources = ["competitive_population_joint_test.json.gz", "competitive_luan_des_verified.json.gz",
                  "competitive_luan_scores.json.gz", "competitive_h1_matched_scores.json.gz"]
    population, references, bulk, matched = [load(name) for name in h1_sources]
    targets = population["targets"]
    if targets != references["targets"] or targets != bulk["targets"] or len(targets) != matched["n"]:
        raise ValueError("H1 scores and paired comparisons use different interventions")
    model = "signed25_empirical"
    metric = "Historical aggregate"
    score = population["summary"][model]["aggregate"]
    baseline = {name: references["methods"][name]["summary"]["historical_anchor_score"]
                for name in matched["compared"]}
    h1 = add("h1_population_test100", "H1 single-cell response to CRISPRi, original Arc TEST100",
             "historical anchor-normalized score", {model: score, **baseline}, model,
             {"interventions": len(targets), "genes": population["genes"], "perturbed_cells": sum(population["counts"][1:]),
              "control_cells": population["counts"][0]},
             "H1 training perturbations and untreated cells, public target names, group sizes and six donor screens. "
             "The processed KOLF2.1J data used here were released in 2026.",
             "H1 TRAIN150 supplied expression and differential-expression evidence. H1 VALIDATION50 selected the "
             "signed25 mean and empirical population renderer separately before their fixed composition.",
             "Retrospective evaluation on the previously examined public TEST100. Historical Cell-Eval combines "
             "differential-expression overlap, perturbation discrimination and mean-expression error.",
             h1_sources, metric)
    h1["comparator_inputs"] = {name: ("Published author prediction profiles, generated with Luan V5's own inputs."
                                     if name == "Luan_V5" else "Calibrated Liu bilinear with the same six donor screens.")
                               for name in baseline}
    h1["same_input_comparison"] = compare(metric, score, {k: v for k, v in baseline.items() if k != "Luan_V5"})
    h1["paired_target_bootstrap"] = {"draws": matched["bootstrap_draws"], "comparisons": {
        name: {"gain": record["aggregate_gain"], "gain_95_interval": record["paired_interval"]}
        for name, record in matched["compared"].items()}}
    for name, record in matched["compared"].items():
        if not math.isclose(score - baseline[name], record["aggregate_gain"], abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"H1 paired gain disagrees with the original {name} score")
    h1["forecast_sha256"] = {"signed25_mean_bank": population["means_sha256"],
                             "signed25_population_de": population["prediction_sha256"],
                             "Luan_V5": bulk["prediction_sha256"], "six_donor_reference_bank": bulk["input_sha256"]["kolf.npz"]}

    feng_sources = ["competitive_fresh_quantile_matched_scores.json.gz", "competitive_fresh_quantile_matched_liu.json.gz",
                    "competitive_fresh_quantile_scores.json.gz"]
    feng_matched, comparator_fit, project = [load(name) for name in feng_sources]
    if (feng_matched["project_sha256"] != project["frozen_sha256"]
            or feng_matched["comparator_sha256"] != comparator_fit["bank_sha256"]
            or feng_matched["n"] != len(project["names"]) or feng_matched["genes"] != comparator_fit["downstream_genes"]):
        raise ValueError("Feng matched scoring records and forecast seals differ")
    feng_scores = feng_matched["scores"]
    feng = add("feng_expression_385", "Feng iPSC downstream RNA responses for newly reserved interventions",
               "Feng adjusted-expression residual", {k: v["mae"] for k, v in feng_scores.items()}, "selected",
               {"interventions": feng_matched["n"], "genes": feng_matched["genes"]},
               "KOLF donor responses plus earlier Feng development and validation interventions.",
               f"Conditional median fit using {comparator_fit['n_development']} development interventions. "
               f"Comparator settings selected on {comparator_fit['n_validation']} validation interventions "
               "with MAE on the same 4,494 genes.",
               "385 of 500 reserved KOLF targets had Feng outcomes. The original forecasts were sealed before acquisition. "
               "The matched reference validation was rerun after the first test summary had been examined.", feng_sources)
    feng["paired_target_bootstrap"] = {"draws": 10000, "comparisons": {
        name: {"gain": v["error_reduction_vs_conditional"], "gain_95_interval": v["paired_interval"]}
        for name, v in feng_scores.items() if name != "selected"}}
    feng["forecast_sha256"] = {"conditional_median_bank": feng_matched["project_sha256"],
                               "matched_reference_bank": feng_matched["comparator_sha256"]}

    blend_sources = [f"competitive_feng_blend_{key}.json.gz" for key in ("roster", "liu", "frozen", "scores")]
    roster, liu, seal, blend = [load(name) for name in blend_sources]
    if (seal["bank_sha256"] != blend["bank_sha256"] or seal["reference_sha256"] != liu["bank_sha256"]
            or seal["registration_sha256"] != hashes[blend_sources[0]] or seal["selection_sha256"] != hashes[blend_sources[1]]
            or roster["held"] != liu["held_targets"] or len(roster["held"]) != blend["reserved"]
            or set(roster["held"]) != set(blend["targets"]).union(blend["missing"])
            or len(blend["targets"]) != blend["received"] or len(roster["genes"]) != blend["readouts"] + len(blend["dropped_genes"])):
        raise ValueError("Fresh Feng benchmark axes or forecast receipts disagree")
    parents = ("shrunk_slope", "liu_bilinear")
    by_parent = {parent: all(blend["paired"][parent][key] > 0 for key in
                            ("mae_simultaneous_lower", "association_simultaneous_lower")) for parent in parents}
    if by_parent != blend["superiority_by_parent"] or all(by_parent.values()) != blend["superior_on_both"]:
        raise ValueError("Feng superiority decision differs from the registered lower bounds")
    for key, metric, units, estimate, paired_method in (
        ("mae", "MAE", "Feng adjusted-expression residual", "mae", "paired_target_bootstrap"),
        ("association", "Matched correlation advantage", "Pearson correlation difference", "specificity", "paired_target_jackknife"),
    ):
        scores = {method: values[estimate] for method, values in blend["summary"].items()}
        row = add("feng_blend_360_" + key, "Feng iPSC RNA response on new KOLF intervention identities", units,
                  scores, "blend", {"interventions": blend["received"], "reserved": blend["reserved"], "genes": blend["readouts"]},
                  "KOLF donor perturbation profiles and previously observed Feng development/validation responses.",
                  "Fixed 50/50 mean of shrunk-slope transfer and authentic Liu bilinear. Liu settings selected by "
                  f"downstream MAE on {liu['n_validation']} Feng validation interventions after fitting on {liu['n_development']}.",
                  "All four forecast matrices were sealed before checking Feng outcomes. Correct-versus-mismatched "
                  "association compares each correct correlation with all incorrect target assignments.",
                  blend_sources, metric)
        best = (min if metric == "MAE" else max)(scores, key=scores.get)
        row["best_point_estimate"] = {"method": best, "score": scores[best]}
        row["joint_superiority"] = {"familywise_alpha": .05, "comparisons": 4, "by_parent": by_parent,
                                   "passed": blend["superior_on_both"],
                                   "rule": "All four one-sided Bonferroni-adjusted lower bounds must exceed zero."}
        intervals = {name: {"gain": rec[key + "_gain"], "gain_95_interval": rec[key + "_95"]}
                     for name, rec in blend["paired"].items()}
        for parent in parents:
            intervals[parent]["simultaneous_lower"] = blend["paired"][parent][key + "_simultaneous_lower"]
        row[paired_method] = {"comparisons": intervals}
        if key == "mae":
            row[paired_method]["draws"] = 20000
        else:
            row[paired_method]["method"] = "Delete each target from both the true and predicted profile axes."
        row["forecast_sha256"] = {"bank": seal["bank_sha256"], **seal["arrays"]}

    wtc_sources = ["competitive_wtc11_scores.json.gz", "competitive_wtc11_quantile_scores.json.gz"]
    wtc, secondary = [load(name) for name in wtc_sources]
    primary = wtc["reports"]["h1_depth"]
    supported = wtc["reports"]["h1_depth_strict_liu"]
    conditional = secondary["reports"]["h1_depth"]
    frozen, observed = wtc["frozen"], wtc["observation"]
    if (secondary["canonical_scores_sha256"] != hashes[wtc_sources[0]]
            or secondary["forecast_sha256"] != wtc["conditional_sha256"]
            or conditional["targets"] != primary["targets"]):
        raise ValueError("WTC-11 conditional and joint comparisons use different seals or targets")
    coverage = {"donor_supported": len(frozen["targets"]), "excluded_targets": observed["missing_targets"],
                "fallback_targets": sorted(set(primary["targets"]) - set(supported["targets"])),
                "fully_bilinear_supported": supported["n_targets"], "h1_training_overlap": frozen["overlaps"]["Training"]}
    for suffix, metric, unit, estimate, comparison in (
        ("mae", "MAE", "mean single-cell natural log1p expression change", "mae", "mae_reduction"),
        ("identification", "Perturbation discrimination score", "one minus zero-based rank divided by panel size", "mean_pds", "pds"),
    ):
        scores = {method: record[estimate] for method, record in primary["scores"].items()}
        row = add("wtc11_58_" + suffix, "Independent WTC-11 iPSC CRISPRi downstream RNA", unit, scores, "joint",
                  {"interventions": primary["n_targets"], "genes": primary["n_common_genes"],
                   "evaluated_cells": observed["eligible_cells"], "control_cells": sum(observed["controls"].values()),
                   "libraries": len(observed["controls"])},
                  "All learned methods received the same external KOLF perturbation profile. Changes are anchored "
                  "to measured WTC-11 non-targeting controls in each library.",
                  "The joint and conditional models used earlier H1 training. The Liu authors' bilinear code "
                  "used H1-fitted donor calibration and the registered H1 training-mean fallback for CTBP1.",
                  "Sealed before WTC-11 expression was read. Primary normalization uses 53,912 counts per cell. "
                  "Single-guide cells, at least 50 target and 50 control cells per contributing library, "
                  "own-target gene excluded. Bootstrap resamples targets conditional on the candidate panel.",
                  wtc_sources, metric)
        row["coverage"] = coverage
        row["strict_bilinear_subset"] = {method: record[estimate] for method, record in supported["scores"].items()}
        row["forecast_sha256"] = {"joint_and_liu": frozen["forecasts"], "conditional": wtc["conditional_sha256"]}
        conditional_key = "pds_gain" if comparison == "pds" else comparison
        for name, records, key in (("paired_target_bootstrap", primary["paired_joint"], comparison),
                                   ("conditional_paired_target_bootstrap", conditional["paired"], conditional_key)):
            row[name] = {"draws": secondary["bootstrap_draws"], "comparisons": {
                method: {"gain": record[key]["mean_difference"], "gain_95_interval": record[key]["difference_ci95"],
                         "wins": record[key]["wins"], "ties": record[key]["ties"]}
                for method, record in records.items()}}
        if suffix == "identification":
            row["rank_one"] = {method: record["top1"] for method, record in primary["scores"].items()}

    turin_sources = ["competitive_turin_scores.json.gz", "competitive_turin_frozen.json.gz"]
    turin, turin_fit = [load(name) for name in turin_sources]
    if turin["frozen"] != turin_fit["frozen_sha256"] or turin["targets"] != turin_fit["targets"]:
        raise ValueError("Turin forecast and score receipts disagree")
    # Give the prespecified unchanged baseline priority when several zero-amplitude forecasts tie.
    scores = {"unchanged": turin["scores"]["unchanged"]["mae"]}
    scores.update({name: record["mae"] for name, record in turin["scores"].items() if name != "unchanged"})
    row = add("turin_day0_5_mae", "Independent Turin day-zero WTC11 shRNA responses", "mean single-cell log1p expression change",
              scores, "selected", {"interventions": len(turin["targets"]), "genes": turin["genes"],
                                   "calibration_interventions": len(turin_fit["development"])},
              "KOLF donor response, H1-trained profiles and separate WTC-11 CRISPRi calibration. "
              "Turin measurements supply the local controls for evaluation.",
              "Parent and amplitude selected in the earlier WTC-11 pilot after excluding all Turin targets. "
              "All three calibrated parents selected zero amplitude.",
              "Sealed before reading Turin expression. Independent laboratory using the same WTC11 cell line, "
              "five shRNA targets. All five directly targeted genes were excluded.", turin_sources)
    row["selected_forecast"] = turin["selected"]
    row["improved_against_both"] = turin["improved_against_both"]
    row["registered_comparisons"] = turin["comparisons"]
    row["strongest_tied_comparators"] = sorted(k for k, v in row["comparators"].items() if v == min(row["comparators"].values()))
    row["forecast_sha256"] = {"bank": turin["frozen"]}

    for add_evidence in (add_h1, add_feng, add_sampling, add_states, add_recurrence, add_turin_direct, add_direct_reserve):
        add_evidence(load, add)

    return {"description": "Point estimates on selected published datasets. Positive gain favors the model over "
            "the strongest listed comparator. Rows can share observations. The H1 row identifies the published "
            "reference's separate inputs and reports the strongest identical-input comparison separately. "
            "Bootstrap intervals use the cells or intervention targets specified in each row.",
            "published_benchmark": {
                "citation": "Bennett JJR, Stern AD, Zhang X, Birtwistle MR, Pandey G. Low-frequency ERK and Akt "
                "activity dynamics are predictive of stochastic cell division events. npj Systems Biology and "
                "Applications 10, 65 (2024), Fig. 2d.",
                "paper": "https://doi.org/10.1038/s41540-024-00389-7",
                "authors_notebook": "https://github.com/GauravPandeyLab/predicting-cell-division/blob/"
                "0ca529bead17300a6d60e6c08213c4a0f1bca0ae/notebooks/testing-mcf10a.ipynb",
            }, "source_sha256": hashes, "tasks": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default: standard output).")
    args = parser.parse_args()
    encoded = json.dumps(build(args.results_dir), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
