"""Freeze sustained RNA corrections supported by both Florida and RIKEN."""
from math import exp2, isfinite, log2
from pathlib import Path
from statistics import mean

from forecast_tgfb_lab_consensus import FIT, implied_log_multiplier, rna_fold
from forecast_riken_tgfb_doses import CONSENSUS_SHA
from score_flat90_transfer import RESULTS, read_json, require, save, sha


OUT = RESULTS/"tgfb_two_study_remainder_forecast.json.gz"
PLAN = RESULTS.parent/"docs/TGFB_TWO_STUDY_REMAINDER_PLAN.md"


def correction(florida, riken):
    """Use the least-supported shift after requiring agreement across sensitivities."""
    values = [*florida, *riken]
    require(all(map(isfinite, values)), "Nonfinite donor estimate")
    if not florida or not riken:
        return 0.
    if min(values) > .10:
        return min(values)/2
    if max(values) < -.10:
        return max(values)/2
    return 0.


def forecast():
    require(sha(FIT) == CONSENSUS_SHA, "Changed nine-study donor calibration")
    base = read_json(FIT)
    florida_path = RESULTS/"tgfb_lab_consensus_independent.json.gz"
    riken_path = RESULTS/"tgfb_riken_dose_transfer.json.gz"
    florida = read_json(florida_path)["studies"]["Florida"]["6"]["records"]
    riken = read_json(riken_path)["records"]
    estimates = {}
    gains = base["gains"].copy()
    for gene in base["remainder"]:
        half = base["half_minutes"][gene]
        parent = log2(1+gains[gene])
        f = []
        if gene in florida:
            row = florida[gene]
            require(len(row["omit"]) == 9, "Lost Florida culture omissions")
            f = [implied_log_multiplier(x, 6*1440, half)-parent for x in [row["observed"],*row["omit"]]]
        j = []
        for points in riken.values():
            high = [points["vehicle"][f"0_to_{dose}"].get(gene) for dose in (200,400,800)]
            if all(high):
                j.append(mean(implied_log_multiplier(point["observed"],14*1440,half)-parent for point in high))
        shift = correction(f, j if len(j)==2 else [])
        if shift:
            gains[gene] = exp2(parent+shift)-1
        estimates[gene] = dict(Florida=f, RIKEN=j, shift_log2=shift)
    predicted = {d:{g:rna_fold(gain, d*1440, base["half_minutes"][g]) for g,gain in gains.items()}
                 for d in range(1,9)}
    return dict(gains=gains, reduced=predicted, donors=estimates, remainder=base["remainder"],
                changed=[g for g,r in estimates.items() if r["shift_log2"]], prior_sha256=CONSENSUS_SHA,
                source_sha256={p.name:sha(p) for p in (florida_path,riken_path,PLAN,Path(__file__))})


if __name__ == "__main__":
    save(OUT,forecast())
