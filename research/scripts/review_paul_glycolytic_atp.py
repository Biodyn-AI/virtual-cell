"""Compare unchanged and PFK-activation-proxy fluxes with the held human ATP rates."""
import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np

from review_paul_cdk2_activity import SOURCE_SHA
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from simulate_paul_glycolytic_atp import PLAN, CLOCK, finite, per_thousand_cells


def directional_score(observed, control, predicted, reference, grade_error):
    delta = predicted - reference
    tolerance = max(1e-9, 3*grade_error)
    detected = abs(delta) > tolerance
    return dict(observed_change=observed-control, simulated_change=delta, agreement_tolerance=tolerance,
                observed_fold=observed/control, simulated_fold=predicted/reference if reference else None,
                correct=(delta*(observed-control) > 0) if detected else None)


def run(workbook):
    from openpyxl import load_workbook
    require(sha(workbook)==SOURCE_SHA, "Unexpected ATP source release")
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        records = list(book["Fig. 4"].iter_rows(min_row=55, max_row=71, min_col=11, max_col=16, values_only=True))
    finally:
        book.close()
    frozen = read_json(RESULTS/"paul_pfk_cdk2_activity.json.gz")
    primary = frozen["metabolic_and_OPP_assays"]["ATP_rate_pmol_per_minute_per_1000_cells"]["Glycolytic ATP"]
    measurement = {}
    for target in ("Quiescent", "EV", "siPFKFB3"):
        col = records[0].index(target)
        samples = [r[col] for r in records[1:] if r[col] is not None]
        require(len(samples)==primary[target]["number_measured"] and math.isclose(mean(samples), primary[target]["mean"]),
                "Submitted wells differ from the independently reviewed means")
        measurement[target] = dict(wells=samples, mean=mean(samples), range=[min(samples),max(samples)])
    files = {grade: RESULTS/f"paul_glycolytic_ATP_{grade}.json.gz" for grade in ("standard", "tight")}
    simulations = {grade:read_json(path) for grade,path in files.items()}
    require(all(x["protocol_sha256"]==sha(PLAN) and x["minutes"]==CLOCK for x in simulations.values()), "Changed simulation plan")
    standard, tight = simulations["standard"], simulations["tight"]
    volumes = {"native":5.25, "N2FXm_min":1.422, "N2FXm_max":3.753, "NMR_mean":3.07, "NMR_minus_SD":2.90, "NMR_plus_SD":3.24}
    forecasts, accuracy, errors = {}, {}, {}
    for arm, entry in tight["arms"].items():
        a, b = np.asarray(standard["arms"][arm]["finite_states"]), np.asarray(entry["finite_states"])
        accuracy[arm] = dict(stocks=finite.energy.scaled(np, a[:28], b[:28], 1e-10),
                             meters=finite.energy.scaled(np, a[28:], b[28:], 1e-26))
        require(max(accuracy[arm].values())<=1., "Metabolic precision disagreement: "+arm)
        flux = entry["profiles"][-1]["flux_M_per_min"]["net_glycolytic_ATP"]
        comparison_flux = standard["arms"][arm]["profiles"][-1]["flux_M_per_min"]["net_glycolytic_ATP"]
        errors[arm] = abs(per_thousand_cells(flux-comparison_flux, volumes["native"]))
        forecasts[arm] = {label:per_thousand_cells(flux, volume) for label,volume in volumes.items()}
    contrasts, fits = {}, {}
    for arm in ("native_mitogen", "F26BP_low", "F26BP_affinity", "F26BP_high"):
        for name, observed, control, model, reference in (("mitogen_over_quiescence","EV","Quiescent",arm,"quiescent"),
                                                         ("depleted_over_mitogen","siPFKFB3","EV","native_mitogen",arm)):
            contrasts[f"{arm}_{name}"] = directional_score(measurement[observed]["mean"], measurement[control]["mean"],
                forecasts[model]["native"], forecasts[reference]["native"], max(errors[model],errors[reference]))
        fits[arm] = {}
        for target, name in (("Quiescent","quiescent"),("EV",arm),("siPFKFB3","native_mitogen")):
            observed, predicted = measurement[target], forecasts[name]["native"]
            lower, upper = observed["range"]
            fits[arm][target] = dict(observed_over_simulated=observed["mean"]/predicted if predicted>0 else None,
                                     within_well_range=lower<=predicted<=upper,
                                     signed_error_pmol_min_1000_cells=predicted-observed["mean"])
    grade = tight["arms"]["F26BP_affinity"]
    net = [p["flux_M_per_min"]["net_glycolytic_ATP"] for p in grade["profiles"]]
    gross = [p["flux_M_per_min"]["payoff"] for p in grade["profiles"]]
    return dict(workbook_sha256=SOURCE_SHA, registration_sha256=sha(PLAN), simulation_sha256={g:sha(p) for g,p in files.items()},
                measurement=measurement, volumes_pL=volumes, per_1000_cell_forecasts=forecasts, source_fits=fits,
                directional_comparisons=contrasts, solver_scaled_errors=accuracy,
                max_endpoint_flux_precision_difference_pmol_min_1000_cells=max(errors.values()),
                basal_ATPase_capacity_native_volume=per_thousand_cells(tight["ATPase_capacity_M_per_min"], volumes["native"]),
                affinity_time_course_pmol_min_1000_cells=dict(minutes=CLOCK,
                    net=[per_thousand_cells(f, volumes["native"]) for f in net],
                    gross=[per_thousand_cells(f, volumes["native"]) for f in gross]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    save(RESULTS/"paul_glycolytic_ATP_review.json.gz", run(args.workbook))
