"""Freeze and score the distinct, single-array Matrigel transfer experiment."""
import argparse
import csv
import gzip
import math
from pathlib import Path
from statistics import median, quantiles

from score_flat90_protocol_challenge import (FORECAST, REGISTRATION, common, observed_curves,
                                              read_signals, sample_titles, score_panel)

SERIES = "GSE18938"
GROUPS = [["GSM469156"], ["GSM469161"]]
MINUTES = [0, 2160]
PROTOCOL = common.ROOT / "docs/FLAT90_MATRIGEL_CHALLENGE.md"
SEAL = common.RESULTS / "flat90_matrigel_freeze.json"


def signal_scale(values):
    typical, upper = median(values), quantiles(values, n=100, method="inclusive")[98]
    if upper <= 30 and typical < 20:
        return "log2"
    if upper > 100 and typical > 15:
        return "linear"
    raise ValueError(f"Ambiguous intensity scale (median {typical}, p99 {upper})")


def forecast(path, arm):
    import numpy as np
    from fit_erk_rna_response import solve
    from forecast_flat_rna_promoters import assay_folds
    from predict_egf_glycolysis import scaled
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    from vhcell.preincubation import add_ligand_bolus
    sbml_hash = common.sha(path)
    common.require(sbml_hash == common.read_json(FORECAST[arm])["sbml_sha256"], "Donor model identity")
    rhs = ConcentrationRHS(path.read_text(), dict.fromkeys(LIGANDS, 0.))
    genes = sorted(common.read_json(REGISTRATION)["identity"])
    mrna = [rhs.species.index("m_" + g) for g in genes]
    standard, scenarios = {}, {}
    for tolerance in [1e-9, 1e-11]:
        vehicle = solve(rhs, rhs.initial_state.copy(), MINUTES, tolerance).y
        for dose in [20, 10]:
            treated = solve(rhs, add_ligand_bolus(rhs.species, rhs.initial_state, "E", dose * .156),
                            MINUTES, tolerance).y
            if tolerance == 1e-9:
                standard[dose] = [vehicle, treated]
            else:
                agreement = [scaled(np, old, new, 1e-9) for old, new in zip(standard[dose], [vehicle, treated])]
                common.require(all(math.isfinite(v) and 0 <= v <= 1 for v in agreement), "Solver convergence")
                folds = assay_folds(treated[mrna], vehicle[mrna], MINUTES, MINUTES)
                scenarios[str(dose)] = dict(agreement=agreement, folds={g: f.tolist() for g, f in zip(genes, folds)})
    return dict(series=SERIES, minutes=MINUTES, reference="matched untreated", withdrawal_h=0,
                sbml_sha256=sbml_hash, scenarios=scenarios)


def forecast_path(arm):
    return common.RESULTS / f"flat90_matrigel_{arm}_forecast.json.gz"


def freeze(raw, arms):
    registration = common.read_json(REGISTRATION)
    roster = common.read_json(common.REG)["genes"]
    # The original 24h fold is a labelled persistence benchmark at 36h.
    empirical = {g: [1., 2**(.5 * roster[g]["train_log2"])] for g in registration["identity"]}
    titles = sample_titles(raw, SERIES)
    common.require([titles[s[0]] for s in GROUPS] == ["MCF10A 1.5days", "MCF10A EGF treated 1.5days"],
                   "Incorrect parental 36h samples")
    common.require(common.sha(raw / "GPL6244.annot.gz") == registration["source_sha256"]["GPL6244.annot.gz"],
                   "Platform identity changed")
    forecasts = {}
    for arm in arms:
        p = forecast_path(arm)
        f = common.read_json(p)
        common.require(f["series"] == SERIES and f["minutes"] == MINUTES and f["reference"] == "matched untreated"
                       and f["sbml_sha256"] == common.read_json(FORECAST[arm])["sbml_sha256"]
                       and all(set(s["folds"]) == set(empirical) for s in f["scenarios"].values())
                       and set(f["scenarios"]) == {"20", "10"}, "Missing prospective grid")
        forecasts[arm] = common.sha(p)
    return dict(protocol_sha256=common.sha(PROTOCOL), scorer_sha256=common.sha(Path(__file__)),
                parent_scorer_sha256=common.sha(common.ROOT / "scripts/score_flat90_protocol_challenge.py"),
                registration_sha256=common.sha(REGISTRATION), native_registration_sha256=common.sha(common.REG),
                inputs={p.name: common.sha(p) for p in (raw / "study-GSE18938.soft", raw / "samples-GSE18938.soft",
                       raw / "GPL6244.annot.gz", raw / "value-schema-GSE18938.txt")},
                all_sample_titles=titles, empirical=empirical, forecasts=forecasts)


def evaluation(raw, sealed):
    registration = common.read_json(REGISTRATION)
    probes = registration["studies"]["GSE33538"]["probes"]
    target_ids = {g["entrez_id"] for g in registration["identity"].values()}
    background = set()
    with gzip.open(raw / "GPL6244.annot.gz", "rt") as stream:
        for line in stream:
            if line.strip() == "!platform_table_begin":
                break
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["ID"] == "!platform_table_end":
                break
            ids = {s.strip() for s in row["Gene ID"].split("///")}
            if row["ID"].isdigit() and all(i.isdecimal() for i in ids) and ids.isdisjoint(target_ids):
                background.add(row["ID"])
    path = raw / f"{SERIES}_series_matrix.txt.gz"
    spec = dict(samples=GROUPS, platform="GPL6244", all_sample_titles=sealed["all_sample_titles"])
    signals = read_signals(path, spec, {p for row in probes.values() for p in row} | background)
    non_target = [x for p in background.intersection(signals) for x in signals[p] if math.isfinite(x)]
    common.require(len(non_target) > 1000, "Insufficient scale-classification probes")
    scale = signal_scale(non_target)
    observed, used = observed_curves(probes, signals, [[0], [1]], scale)
    threshold = 5. if scale == "log2" else 2**5
    detectable = {g: [p for p in valid if min(signals[p]) > threshold] for g, valid in used.items()}
    detected, _ = observed_curves(detectable, signals, [[0], [1]], scale)
    scores = {}
    for dose in ("20", "10"):
        models = {arm: common.read_json(forecast_path(arm))["scenarios"][dose]["folds"] for arm in sealed["forecasts"]}
        models["matched_24h_half_persistence"] = sealed["empirical"]
        scores[dose] = {}
        for label, obs in [("complete", observed), ("above_published_threshold", detected)]:
            scores[dose][label] = {}
            for subset, genes in [("targeted", registration["targeted"]), ("resolved", sorted(probes))]:
                summary, losses = score_panel(models, obs, genes)
                scores[dose][label][subset] = dict(summary=summary, losses=losses)
    return dict(series=SERIES, context="3D growth on Matrigel", minutes=MINUTES, sample_groups=GROUPS,
                matrix_sha256=common.sha(path), matrix_bytes=path.stat().st_size, deposited_scale=scale,
                scale_background=dict(n=len(non_target), median=median(non_target),
                                      p99=quantiles(non_target, n=100, method="inclusive")[98]),
                observed_log2=observed, used_probes=used, detectable_probes=detectable, scores=scores,
                seal_sha256=common.sha(SEAL))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["forecast", "freeze", "score"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--sbml", type=Path)
    parser.add_argument("--arm", choices=FORECAST, default="parent")
    parser.add_argument("--add-arm", choices=["candidate", "synthesis"], action="append", default=[])
    args = parser.parse_args()
    if args.operation == "forecast":
        common.require(args.sbml is not None, "Supply the exact prospective SBML donor")
        common.save(forecast_path(args.arm), forecast(args.sbml, args.arm))
    elif args.operation == "freeze":
        common.save(SEAL, freeze(args.raw, ["parent", *args.add_arm]))
    else:
        sealed = common.read_json(SEAL)
        common.require(sealed == freeze(args.raw, list(sealed["forecasts"])), "Matrigel seal changed")
        common.save(common.RESULTS / "flat90_gse18938_matrigel_score.json.gz", evaluation(args.raw, sealed))
