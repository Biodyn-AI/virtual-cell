"""Add the validation-selected H1 population taper and its matched retrospective comparisons."""

import math


def add_rows(load, add):
    sources = [
        "competitive_population_shrink30_test.json.gz",
        "competitive_population_shrink30_decision.json.gz",
        "competitive_population_joint_test.json.gz",
        "competitive_luan_des_verified.json.gz",
        "competitive_luan_scores.json.gz",
    ]
    final, selection, joint, literature, bulk = [load(name) for name in sources]
    if any(record["targets"] != final["targets"] for record in (joint, literature, bulk)):
        raise ValueError("H1 intervention axes differ between population and comparator reports")
    if (
        final["split"] != "test"
        or selection["split"] != "validation"
        or selection != final["decision"]
        or selection["means_sha256"] != final["means_sha256"]
        or selection["selected"] != "abundant"
    ):
        raise ValueError("H1 taper selection is inconsistent with the frozen test forecast")

    original = "signed25_empirical"
    liu = "liu_six_calibrated_selected_gain"
    model = "abundance_taper_empirical"
    summary = final["summary"]
    estimates = {
        model: summary["abundant"]["aggregate"],
        original: joint["summary"][original]["aggregate"],
    }
    for name in (liu, "Luan_V5"):
        estimates[name] = literature["methods"][name]["summary"]["historical_anchor_score"]
    comparisons = {}
    for name in (original, liu, "Luan_V5"):
        key = "abundant" if name == original else "abundant_vs_" + name
        contrast = final["paired"][key]
        if not math.isclose(estimates[model] - estimates[name], contrast["aggregate"], abs_tol=1e-12):
            raise ValueError(f"H1 aggregate difference disagrees with the matched {name} report")
        comparisons[name] = {
            "gain": contrast["aggregate"],
            "gain_95_interval": contrast["aggregate_interval"],
        }

    row = add(
        "h1_population_taper_test100",
        "H1 physical RNA populations, abundance-protected taper on original Arc TEST100",
        "historical anchor-normalized score",
        estimates,
        model,
        {
            "interventions": len(final["targets"]),
            "genes": final["genes"],
            "control_cells": joint["counts"][0],
            "perturbed_cells": sum(joint["counts"][1:]),
        },
        "H1 untreated and TRAIN150 cells, public intervention names and group sizes, and six donor screens "
        "including the 2026 processed KOLF2.1J release.",
        "The original donor-direction and DE-priority models use H1 training data. H1 VALIDATION50 "
        "selected one of six fixed taper candidates on precision and aggregate.",
        "Retrospective evaluation on the previously studied TEST100. The original default was retained "
        "after the taper's aggregate fell. One physical population supplies DE, identification and MAE.",
        sources,
        "Historical aggregate",
    )
    row["comparator_inputs"] = {
        original: "Same untreated cells, signed25 mean, perturbation identities, six-donor screens and cell counts.",
        liu: "Calibrated Liu bilinear model using the same six donor screens.",
        "Luan_V5": "Published author-generated Luan V5 forecasts with the authors' own inputs.",
    }
    best = max((original, liu), key=estimates.get)
    row["same_input_comparison"] = {"best_comparator": best, "gain": estimates[model] - estimates[best]}
    row["paired_target_bootstrap"] = {"draws": 10000, "comparisons": comparisons}
    row["changed_gene_calls"] = {
        "false_positives_removed": summary["old"]["fp"] - summary["abundant"]["fp"],
        "true_positives_lost": summary["old"]["tp"] - summary["abundant"]["tp"],
        "confirmed_differentially_expressed": final["measured_calls"],
    }
    row["forecast_sha256"] = {
        "taper_mean_bank": final["means_sha256"],
        "native_p_value_corrections": final["precision_sha256"],
        "parent_signed25_mean_bank": joint["means_sha256"],
        "Luan_V5": bulk["prediction_sha256"],
        "six_donor_reference_bank": bulk["input_sha256"]["kolf.npz"],
    }
