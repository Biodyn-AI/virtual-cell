"""Compare frozen cytosolic stock ratios with whole-cell abundance per protein."""
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "results/egf_glycolysis_prediction.json": "ad6ab223cab43d3f4ad0354c0da33e7041969358c1014366ec2859158d6cf37e",
    "results/mcf10a_egf_polar_metabolites.json": "7b552feb03075fa3b7272b190ce19b852e6d5f31772c91f85a1556652dd5b27b",
}
STOCK_TO_ASSAY = {
    "ATP": "ATP", "ADP": "ADP", "AMP": "AMP", "G6P": "glucose-6-phosphate",
    "F6P": "fructose-6-phosphate", "F16BP": "Fructose 1,6-bisphosphate",
    "ThreePG": "3-phosphoglycerate", "PEP": "phosphoenolpyruvate", "Lactate": "lactate",
}


def score_point(model_log2, run_ratios):
    if (len(run_ratios) != 2 or not math.isfinite(model_log2)
            or any(not math.isfinite(x) or x <= 0 for x in run_ratios)):
        raise ValueError("Expected model log ratio and two positive biological-run ratios")
    observed = fmean(math.log2(x) for x in run_ratios)
    return dict(observed_fold=2.**observed, observed_run_folds=run_ratios, model_log2=model_log2,
                observed_log2=observed, absolute_error_log2=abs(model_log2-observed),
                no_change_absolute_error_log2=abs(observed),
                both_runs_same_direction=(run_ratios[0]-1)*(run_ratios[1]-1)>0)


def compare():
    inputs = []
    for file, expected in INPUTS.items():
        body = (ROOT/file).read_bytes()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError("Input checksum mismatch: " + file)
        inputs.append(json.loads(body))
    forecast, assay = inputs
    hours = forecast["time_hours"]
    if not forecast["passed"] or hours != assay["ratio_order_hours"] or hours != [24, 48]:
        raise ValueError("Forecast or sample times differ")
    if set(STOCK_TO_ASSAY.values()) != set(assay["metabolites"]):
        raise ValueError("Unmatched study target")
    points = {}
    for stock, label in STOCK_TO_ASSAY.items():
        target = assay["metabolites"][label]
        wells = target["values"]
        if len(wells) != 2 or any(len(row) != 9 for row in wells):
            raise ValueError("Expected vehicle, 24h and 48h triplicates in each run")
        for j, hour in enumerate(hours):
            start = 3*(j+1)
            ratios = [fmean(row[start:start+3])/fmean(row[:3]) for row in wells]
            point = score_point(forecast["forecast"][stock]["tight_log2_EGF_over_vehicle"][j], ratios)
            if not math.isclose(point["observed_fold"], target["geometric_means"][j], rel_tol=1e-8):
                raise ValueError("Well-level replay disagrees with published-precision reconstruction")
            points.setdefault(stock, {})[hour] = point
    summary = {}
    for group in ("all_nine", "excluding_PEP"):
        for hour in hours:
            rows = [states[hour] for stock, states in points.items() if group == "all_nine" or stock != "PEP"]
            summary.setdefault(group, {})[hour] = dict(
                count=len(rows), mae_log2=fmean(x["absolute_error_log2"] for x in rows),
                no_change_mae_log2=fmean(x["no_change_absolute_error_log2"] for x in rows),
                maximum_model_absolute_log2=max(abs(x["model_log2"]) for x in rows),
                concordant_biological_run_directions=sum(x["both_runs_same_direction"] for x in rows))
    return dict(input_sha256=INPUTS, hours=hours, stock_to_assay=STOCK_TO_ASSAY, comparisons=points,
                summaries=summary, fit=False, scope="Operational comparison of a single-route EGF forecast with bulk metabolomics")


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True, allow_nan=False))
