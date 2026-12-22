"""Score a two-library pilot forecast separately in the three WTC11 developmental states."""

import math


def add_rows(load, add):
    files = [
        "competitive_wtc_recurrence30_" + name + ".json.gz" for name in ("panel", "forecasts", "scores")
    ]
    panel, forecast, report = [load(name) for name in files]
    states = {"stem": "iPSCs", "cm": "cardiomyocytes", "npc": "neural progenitors"}
    if (
        report["forecasts"] != forecast["sha256"]
        or report["panel"] != panel["sha256"]
        or forecast["panel_sha256"] != panel["sha256"]
        or report["targets"] != panel["targets"]
    ):
        raise ValueError("Pilot forecasts and measurements differ")
    for state in states:
        fitted = forecast["trained"][state]
        if set(fitted["trained_states"]) != set(states) - {state} or report["settings"][state] != fitted:
            raise ValueError("Pilot coefficient calibration included the receiving state or changed")
    model = "prior_calibrated"
    for state, label in states.items():
        measured = report["reports"][state]
        scores = measured["models"]
        best = measured["best_other_mae"]
        # Put the registered strongest comparator first when zero gain yields an exact tie.
        estimates = {best: scores[best]["mae"], **{k: v["mae"] for k, v in scores.items()}}
        contrast = scores[best]["gain_of_calibrated_over_method"]
        if not math.isclose(estimates[best] - estimates[model], contrast["mean"], abs_tol=1e-12):
            raise ValueError("Pilot paired gain disagrees with the aggregate scores")
        frozen = forecast["trained"][state]
        row = add(
            "wtc_recurrence30_" + state,
            "WTC11 " + label + ", two libraries forecasting the other two",
            "mean absolute difference in log1p normalized expression",
            estimates,
            model,
            {
                "interventions": len(panel["targets"]),
                "downstream_genes": report["genes"],
                "libraries": 4,
                "complementary_library_splits": measured["splits"],
            },
            "Two treated receiving libraries for every same intervention, with their own non-targeting controls. "
            "External donor or cross-state controls receive their corresponding source data only.",
            "Common and intervention-specific multipliers learned from reciprocal library splits in the other "
            "two WTC11 states. The recipient's two prior libraries supply the RNA response template.",
            "Retrospective within-experiment sequencing-library recurrence in the same line and laboratory. "
            "The complementary pair uses different treated cells and NT controls. Six overlapping splits "
            "are averaged within each intervention before inference.",
            files,
            "MAE",
        )
        row["external_calibration_states"] = frozen["trained_states"]
        row["pilot_gains"] = {
            "common": frozen["mean_gain"],
            "intervention_specific": frozen["specific_gain"],
        }
        row["paired_target_bootstrap"] = {
            "draws": report["target_bootstrap_draws"],
            "comparator": best,
            "gain": contrast["mean"],
            "gain_95_interval": contrast["interval"],
            "wins": contrast["wins"],
        }
        row["forecast_sha256"] = {
            "pilot_forecasts": forecast["sha256"],
            "intervention_panel": panel["sha256"],
        }
