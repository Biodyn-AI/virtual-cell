"""Summarize the two prespecified 24-hour protein nominees using the complete measured field."""

import argparse
import json
from pathlib import Path

from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_transfer_score import PRIMARY
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import NOMINEE


def matched_public_budget(errors, methods):
    out = {}
    for model in methods:
        earlier = errors["original_budget/" + model + "/full/direct/median"]
        expanded = errors[model + "/direct/median"]
        out[model] = {
            "protein": earlier,
            "peptide": expanded,
            "gain_with_peptides": earlier - expanded,
        }
    return out


def summarize(original, peptide):
    files = {
        "original": original / "scores.json",
        "expanded": peptide / "mixed_budget_scores.json",
        "strict_novelty": peptide / "strict_gene_novelty_scores.json",
        "physical_validation": original / "controls/all_budget_physical_reviews.json",
        "matched_references": original
        / "sensitivity/zero_reference/all_frozen_model_errors.json",
    }
    source = {k: json.loads(p.read_text()) for k, p in files.items()}
    lower_nominee = "original_budget/" + NOMINEE
    output = {
        "sealed_methods": {
            "protein": 266,
            "additional_peptide": 76,
            "additional_time_controls": 15,
        },
        "input_sha256": {k: digest(p) for k, p in files.items()},
        "sites": {},
    }
    for site, panel in source["expanded"]["sites"].items():
        full = panel["all"]
        lower = source["original"]["sites"][site]["assays"]["all"]
        errors = full["all_mae"]
        if (
            len(errors) != 357
            or len(lower["method_mae"]) != 266
            or len(set(panel["methods"])) != 357
        ):
            raise ValueError("Incomplete competition at " + site)
        if (
            abs(errors[lower_nominee] - lower["candidate_mae"]) > 1e-12
            or abs(errors[PRIMARY] - full["nominee_mae"]) > 1e-12
        ):
            raise ValueError("Registered predictor performance differs across reports")
        source_check = json.loads(
            (original / "controls" / (site + "_held_physical_review.json")).read_text()
        )
        independent = json.loads(
            (original / "controls" / (site + "_all_budget_review.json")).read_text()
        )
        if independent["maximum_score_error"] > 1e-12 or any(
            abs(independent["median_mae"][n] - e) > 1e-12 for n, e in errors.items()
        ):
            raise ValueError("Independent numerical error differs")
        native = {
            "id": lower_nominee,
            "mae": errors[lower_nominee],
            "rank_within_original": lower["rank"],
            "rank_in_union": 1
            + sum(e < errors[lower_nominee] - 1e-12 for e in errors.values()),
            "strongest_original": lower["strongest"],
            "strongest_original_mae": lower["strongest_mae"],
            "gain_over_strongest_original": lower["margin"],
            "reselected_original_ci95": {
                g: x["ci95"] for g, x in lower["uncertainty"].items()
            },
        }
        expanded = {
            k: full[k]
            for k in ("nominee_mae", "rank", "strongest", "strongest_mae", "gain")
        }
        expanded.update(
            id=PRIMARY,
            reselected_union_ci95={
                g: x["margin_ci95"] for g, x in full["uncertainty"].items()
            },
        )
        references = {}
        for state, r in full["repeat_reference"].items():
            references[state] = {
                "genes": r["genes"],
                "observations": r["observations"],
                "other_culture_mae": r["other_physical_mae"],
                "protein_nominee_mae": r["method_mae"][lower_nominee],
                "peptide_nominee_mae": r["method_mae"][PRIMARY],
            }
        unique = source["strict_novelty"][site]
        output["sites"][site] = {
            "issued": full["enrolled"],
            "measured": full["observed"],
            "registered_protein": native,
            "registered_peptide": expanded,
            "other_physical_reference": references,
            "constant_mae": errors["original_budget/classical/native/constant"],
            "single_rate_mae": errors["original_budget/classical/native/single_rate"],
            "public_fixed_direct_median": matched_public_budget(
                errors, ["tabicl", "tabdpt", "kumo_small", "kumo_medium", "kumo_large"]
            ),
            "strict_previously_unseen_genes": {
                "issued": unique["issued"],
                "measured": unique["measurable"],
            },
            "physical_gene_observations": source_check["measured_gene_samples"],
            "native_peptide_charge_records": source_check[
                "native_peptide_charge_records"
            ],
            "maximum_independent_mae_difference": independent["maximum_score_error"],
        }
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("peptide", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    immutable(args.output, summarize(args.original, args.peptide))
