"""Validate the coupled fourteen-day trajectories and freeze the dose response before reading MYC."""
from pathlib import Path

from forecast_riken_tgfb_doses import OUT as REDUCED
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_emt_myc_native import arm_difference
from score_tgfb_six_day_native import compare_grades


OUT = RESULTS/"tgfb_riken_native_dose_forecast.json.gz"


def freeze():
    calibrated = read_json(REDUCED)
    reference = read_json(RESULTS/"tgfb_eight_day_native_consensus_emt_myc_tight.json.gz")
    by_gate, inputs, checks = {}, {}, {}
    for dose in (12.5,25,50,100,200):
        runs = []
        for grade in ("tight","standard"):
            path = RESULTS/f"tgfb_fourteen_day_native_consensus_emt_myc_{dose}pM_{grade}.json.gz"
            inputs[path.name] = sha(path)
            runs.append(read_json(path))
        tight, standard = runs
        gate = calibrated["gate"][str(dose)]
        require(all(r["RIKEN_exposure"]=={"pM":dose,"fraction":gate} and
                    r["minutes"][-1] == 20160 and r["sbml_sha256"] == reference["sbml_sha256"]
                    and r["chain_costs"] == reference["chain_costs"] for r in runs), "Changed active cell or exposure")
        checked = compare_grades(tight,standard)
        checked["earlier_control_diff"] = arm_difference(tight["arms"]["0"],reference["arms"]["0"],len(reference["minutes"]))
        if gate == 1.:
            checked["earlier_treated_diff"] = arm_difference(tight["arms"]["1"],reference["arms"]["1"],len(reference["minutes"]))
        require(max(v for k,v in checked.items() if k.startswith("earlier_")) < .0001, "Earlier trajectory changed")
        checks[str(dose)] = checked
        by_gate[gate] = {g:series[-1] for g,series in tight["rna_log2"].items()}
    predictions = {dose:by_gate[gate] for dose,gate in calibrated["gate"].items() if gate > 0}
    return dict(predicted=predictions, checks=checks, condition="reference growth medium",
                source_sha256=inputs, reduced_forecast_sha256=sha(REDUCED),
                MYC_plan_sha256=sha(RESULTS.parent/"docs/TGFB_RIKEN_MYC_PLAN.md"))


if __name__ == "__main__":
    save(OUT,freeze())
