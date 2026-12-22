"""Seal eight-day native and reduced RNA forecasts with a separate MGH donor omission."""
from pathlib import Path

from forecast_tgfb_lab_consensus import FIT, consensus_gain, rna_fold
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_emt_myc_native import arm_difference
from score_tgfb_six_day_native import compare_grades
from simulate_tgfb_six_day_native import CONSENSUS_SEAL

OUT = RESULTS / "tgfb_lab_consensus_native_forecast.json.gz"
RECEIVERS = Path(__file__).resolve().parents[1] / "docs/TGFB_LAB_CONSENSUS_RECEIVERS.md"


def freeze():
    require(sha(FIT) == CONSENSUS_SEAL, "Consensus fit changed")
    fit = read_json(FIT)
    reference = RESULTS / "tgfb_eight_day_native_weighted_emt_myc_tight.json.gz"
    parent = read_json(reference)
    paths = [RESULTS / f"tgfb_eight_day_native_consensus_emt_myc_{grade}.json.gz" for grade in ("tight","standard")]
    tight, standard = map(read_json, paths)
    require(tight["sbml_sha256"] == standard["sbml_sha256"] == "c4e4c5e77ebe5bc2b16dd3c867cea9df6155e48dbe90aaa414dd732e7eed4d3e"
            and tight["chain_costs"] == parent["chain_costs"] and len(tight["chain_costs"]) == 9, "Changed cell or chain costs")
    checks = compare_grades(tight,standard)
    control_error = arm_difference(tight["arms"]["0"],parent["arms"]["0"],len(parent["minutes"]))
    require(control_error < 1e-5 and parent["minutes"]==tight["minutes"], "Unexposed paired trajectory changed")
    omit = {g:consensus_gain({k:[v] for k,v in labs.items() if k!="GSE89152"}) for g,labs in fit["per_lab_log_multiplier"].items()}
    forecasts = {}
    for day in range(1,9):
        i = tight["minutes"].index(day * 1440)
        forecasts[str(day)] = {g:dict(constant=0., native_weighted=parent["rna_log2"][g][i],
            native_consensus=tight["rna_log2"][g][i], reduced_consensus=fit["reduced"][str(day)][g],
            reduced_omit_MGH=rna_fold(omit[g],day*1440,fit["half_minutes"][g])) for g in fit["gains"]}
    return dict(days=forecasts, fit_sha256=CONSENSUS_SEAL, historical=fit["historical"], remainder=fit["remainder"],
                MYC={str(d):{label:run["rna_log2"]["MYC"][run["minutes"].index(d*1440)]
                            for label,run in (("native_weighted",parent),("native_consensus",tight))}
                    for d in range(1,9)}, full_cell_checks=checks, inactive_control_relative_error=control_error,
                omitted_MGH_gains=omit, receipts={p.name:sha(p) for p in [*paths,reference,RECEIVERS]})


if __name__ == "__main__":
    save(OUT, freeze())
    print(sha(OUT))
