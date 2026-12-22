"""Estimate sustained TGFβ production multipliers with equal weight per donor laboratory."""
import math
from pathlib import Path
from statistics import mean, median

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL

FIT = RESULTS / "tgfb_lab_consensus_fit.json.gz"
PLAN = Path(__file__).resolve().parents[1] / "docs/TGFB_LAB_CONSENSUS_PLAN.md"


def implied_log_multiplier(log_fold, minutes, half_minutes):
    require(all(map(math.isfinite, (log_fold, minutes, half_minutes))) and min(minutes, half_minutes) > 0,
            "Invalid RNA measurement or turnover time")
    fraction = -math.expm1(-math.log(2) * minutes / half_minutes)
    return math.log2(max(.05, min(4., 1 + math.expm1(math.log(2)*log_fold)/fraction)))


def consensus_gain(lab_multipliers):
    # Two neutral pseudo-studies shrink discordant signs towards a constant birth rate.
    if len(lab_multipliers) < 3:
        return 0.
    return 2**median([0., 0., *(median(v) for v in lab_multipliers.values())]) - 1


def rna_fold(gain, minutes, half_minutes):
    return math.log2(1 - gain * math.expm1(-math.log(2) * minutes / half_minutes))


def fit():
    require(sha(SEALED) == SEAL, "RNA registration changed")
    half = {g: r["half_minutes"] for g,r in read_json(SEALED)["genes"].items()}
    observations, receipts = {}, {}
    def source(name):
        path = RESULTS / (name+".json.gz")
        receipts[path.name] = sha(path)
        return read_json(path)
    def add(lab, day, records, field):
        clocks = observations.setdefault(lab, {})
        require(day not in clocks, "Repeated study clock")
        clocks[day] = {g: mean(row[field]) if isinstance(row[field], list) else row[field]
                       for g,row in records.items() if g in half}
    for lab, clocks in source("tgfb_sustained_rna_transfer")["cohorts"].items():
        for hour, point in clocks.items():
            add(lab, int(hour)//24, point["records"], "paired_log2")
    for lab, clocks in source("tgfb_six_day_native_transfer")["cohorts"].items():
        for day, point in clocks.items():
            add(lab, int(day), point["records"], "paired_log2")
    for day, point in source("lyon_emt_state_transfer")["outcomes"].items():
        if int(day) >= 2:
            add("Lyon", int(day), point["whole_library"]["records"], "paired_log2")
    for day, point in source("tgfb_polish_native_transfer")["outcomes"]["whole_library"].items():
        if int(day) >= 2:
            add("Poland", int(day), point["records"], "observed")
    matched = source("tgfb_contemporaneous_native_scored")
    add("GSE145850", 2, matched["sensitivity_day2"]["CPM"]["genes"], "observed_log2")
    add("GSE81955", 3, matched["primary"]["GSE81955_day3"]["genes"], "observed_log2")
    nine = source("rna_replication_nine_studies")
    require(set(half) == set(nine["per_gene_study_gains"]) and len(half)==89 and len(observations)==9,
            "Changed gene or donor roster")
    remainder = sorted(set(half)-set(nine["thresholds"]["0.05"]["replicated"]))
    gains, estimates, holdouts = {}, {}, {}
    for gene in sorted(half):
        estimates[gene] = {}
        for lab, clocks in observations.items():
            values = [implied_log_multiplier(row[gene], day*1440, half[gene]) for day,row in clocks.items() if gene in row]
            if values:
                estimates[gene][lab] = median(values)
        donors = {lab:[v] for lab,v in estimates[gene].items()}
        gains[gene] = consensus_gain(donors)
        for omitted in observations:
            gain = consensus_gain({lab:v for lab,v in donors.items() if lab!=omitted})
            rows = [(row[gene], rna_fold(gain, day*1440, half[gene])) for day,row in observations[omitted].items() if gene in row]
            if rows:
                holdouts.setdefault(omitted,{})[gene] = mean(abs(v)-abs(v-p) for v,p in rows)
    return dict(gains=gains, half_minutes=half, historical=read_json(SEALED)["historical"], remainder=remainder,
                per_lab_log_multiplier=estimates, donor_days={s:sorted(v) for s,v in observations.items()},
                retrospective_omitted_lab_gains=holdouts, reduced={str(day):{g:rna_fold(gain,day*1440,half[g])
                for g,gain in gains.items()} for day in range(1,9)}, source_sha256=receipts, parent_sha256=SEAL,
                plan_sha256=sha(PLAN), runner_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(FIT, fit())
    print(sha(FIT))
