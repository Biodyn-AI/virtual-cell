"""Register, freeze and score two external MCF10A RNA challenges with preparation uncertainty."""
import argparse
import csv
import gzip
import math
from pathlib import Path
from statistics import mean, median

import score_flat90_transfer as common
from score_flat90_reserve import zeisel_linear


PROTOCOL = common.ROOT / "docs/FLAT90_PROTOCOL_CHALLENGE.md"
REGISTRATION = common.RESULTS / "flat90_protocol_challenge_registration.json.gz"
FREEZE = common.RESULTS / "flat90_protocol_challenge_freeze.json"
COMPARATOR = common.RESULTS / "flat90_protocol_challenge_zeisel.json.gz"
FORECAST = {arm: common.RESULTS / f"flat90_new_protocol_{arm}.json.gz"
            for arm in ("parent", "candidate", "synthesis")}
PANEL_REG = common.RESULTS / "flat90_amit_registration.json.gz"
HARD_REG = common.RESULTS / "flat90_gse33538_eligibility.json"
DEVELOPMENT = common.RESULTS / "flat90_gse24391_score.json.gz"
MINUTES = [0, 30, 60, 120]
DESIGN = {
    "GSE14987": dict(platform="GPL570", scale="linear", withdrawal=[0, 6, 12, 18, 24], dose=[50],
                     reference="matched_pbs", minutes=[0, 120], central=[24, 50],
                     samples=[[f"GSM{i}" for i in range(374141, 374144)],
                              [f"GSM{i}" for i in range(374147, 374150)]]),
    "GSE33538": dict(platform="GPL6244", scale="log2", withdrawal=[0, 18, 24, 48], dose=[10, 20, 50],
                     reference="own_t0", minutes=MINUTES, central=[24, 20],
                     samples=[[f"GSM{i}", f"GSM{i+1}"] for i in range(829512, 829520, 2)])
}


def select_probes(rows, identity, platform):
    """Require both a unique Entrez ID and symbols resolved to that same current gene."""
    lookup = {entry["entrez_id"]: gene for gene, entry in identity.items()}
    common.require(len(lookup) == len(identity), "Duplicated reference Entrez ID")
    accepted = {gene: [] for gene in identity}
    for row in rows:
        probe = row["ID"]
        if probe == "!platform_table_end":
            break
        gene = lookup.get(row["Gene ID"].strip())
        if gene is None:
            continue
        symbols = {name.strip() for name in row["Gene symbol"].split("///")}
        if symbols and symbols.issubset(identity[gene]["accepted_symbols"]):
            common.require(probe not in accepted[gene], "Duplicate annotated probe")
            accepted[gene].append(probe)
    if platform == "GPL570":
        return {g: sorted(p for p in probes if p.partition("_")[2] == "at") or
                   sorted(p for p in probes if p.endswith("_s_at")) for g, probes in accepted.items()}
    common.require(platform == "GPL6244", "Unexpected platform")
    return {g: sorted(p for p in probes if p.isdecimal()) for g, probes in accepted.items()}


def sample_titles(raw, series):
    titles = {}
    with (raw / f"samples-{series}.soft").open() as stream:
        for line in stream:
            if line.startswith("^SAMPLE = "):
                accession = line.strip().split()[-1]
            elif line.startswith("!Sample_title = "):
                common.require(accession not in titles, "Repeated sample accession")
                titles[accession] = line.strip().partition(" = ")[2]
    return titles


def register(raw):
    roster = common.read_json(common.REG)["genes"]
    ident = {g: dict(entrez_id=e, accepted_symbols=roster[g]["accepted_symbols"])
             for g, e in common.read_json(PANEL_REG)["entrez"].items()}
    hard = common.read_json(HARD_REG)["residual_genes"]
    common.require(len(ident) == 89 and len(hard) == 16 and set(hard).issubset(ident), "Registered roster")
    studies, inputs = {}, {}
    for series, spec in DESIGN.items():
        platform = raw / f"{spec['platform']}.annot.gz"
        with gzip.open(platform, "rt") as stream:
            for line in stream:
                if line.strip() == "!platform_table_begin":
                    break
            probes = select_probes(csv.DictReader(stream, delimiter="\t"), ident, spec["platform"])
        titles = sample_titles(raw, series)
        for time, group in zip(spec["minutes"], spec["samples"]):
            for rep, gsm in enumerate(group, 1):
                condition = (f"si-control at T{time}" if series == "GSE33538" else
                             "vector control" if time == 0 else "EGF stimulation")
                common.require(titles[gsm] == f"{condition}, biological rep{rep}", "Source sample identity")
        schema = raw / f"value-schema-{series}.txt"
        unit = "MAS5 signal intensity" if spec["scale"] == "linear" else "normalized, log2 signal"
        common.require(f"#VALUE = {unit}" in schema.read_text().splitlines(), "Submitted signal scale")
        studies[series] = dict(**spec, probes=probes, all_sample_titles=titles)
        for source in (platform, schema, raw / f"samples-{series}.soft", raw / f"study-{series}.soft"):
            inputs[source.name] = common.sha(source)
    return dict(studies=studies, identity=ident, targeted=hard, source_sha256=inputs,
                registration_sources={p.name: common.sha(p) for p in (common.REG, PANEL_REG, HARD_REG, PROTOCOL)})


def empirical_panel():
    source, roster = common.read_json(DEVELOPMENT), common.read_json(common.REG)["genes"]
    return {g: [zeisel_linear(source["minutes"], source["genes"][g]["observed_log2"], minute,
                              row["train_log2"]) for minute in MINUTES]
            for g, row in roster.items() if not row["quarantine"]}


def load_forecast(path, registration):
    document = common.read_json(path)
    expected = {(h, d) for spec in DESIGN.values() for h in spec["withdrawal"] for d in spec["dose"]}
    common.require(document["minutes"] == MINUTES and
                   document["precision_order"] == ["preparation", "PBS", "EGF"], "Forecast time or precision grid")
    scenarios = {}
    for row in document["scenarios"]:
        key = row["withdrawal_h"], row["dose_ng_ml"]
        common.require(key not in scenarios and set(row["genes"]) == set(registration["identity"]),
                       "Duplicate scenario or incomplete forecast roster")
        series = {name for name, spec in DESIGN.items() if key[0] in spec["withdrawal"] and key[1] in spec["dose"]}
        common.require(set(row["series"]) == series and len(row["all_state_precision"]) == 3 and
                       all(math.isfinite(v) and 0 <= v <= 1 for v in row["all_state_precision"]),
                       "Protocol-study link or numerical agreement")
        common.require(math.isclose(row["dose_nM"], key[1] * .156), "Dose conversion")
        for curves in row["genes"].values():
            for ref in ("own_t0", "matched_pbs"):
                values = curves[ref]
                common.require(len(values) == len(MINUTES) and math.isclose(values[0], 1., abs_tol=1e-8)
                               and all(math.isfinite(v) and v > 0 for v in values), "Invalid forecast array")
        scenarios[key] = row["genes"]
    common.require(set(scenarios) == expected, "Missing or unexpected protocol scenario")
    return scenarios


def seal(registration, arms):
    for arm in arms:
        load_forecast(FORECAST[arm], registration)
    return dict(arms=arms, forecasts={arm: common.sha(FORECAST[arm]) for arm in arms},
                registration_sha256=common.sha(REGISTRATION), protocol_sha256=common.sha(PROTOCOL),
                candidate_protocol_sha256=common.sha(common.ROOT / "docs/FLAT90_PRECURSOR_PROTOCOL.md"),
                comparator_sha256=common.sha(COMPARATOR), development_sha256=common.sha(DEVELOPMENT),
                scoring_code={p.name: common.sha(p) for p in
                              (Path(__file__), Path(common.__file__), Path(common.broad.__file__),
                               common.ROOT / "scripts/score_flat90_reserve.py")})


def read_signals(matrix_path, study, probes):
    signals, metadata = {}, {}
    sample_order = [s for group in study["samples"] for s in group]
    with gzip.open(matrix_path, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for row in reader:
            if row == ["!series_matrix_table_begin"]:
                break
            if row and row[0] in ("!Sample_title", "!Sample_geo_accession", "!Sample_platform_id"):
                metadata[row[0]] = row[1:]
        ids = metadata["!Sample_geo_accession"]
        common.require(ids == list(study["all_sample_titles"]) and
                       metadata["!Sample_title"] == [study["all_sample_titles"][g] for g in ids] and
                       metadata["!Sample_platform_id"] == [study["platform"]] * len(ids) and
                       next(reader) == ["ID_REF", *ids], "Matrix identities disagree with registration")
        columns = [ids.index(gsm) + 1 for gsm in sample_order]
        for row in reader:
            if row == ["!series_matrix_table_end"]:
                return signals
            if row[0] in probes:
                common.require(row[0] not in signals and len(row) == len(ids)+1, "Invalid matrix probe row")
                signals[row[0]] = [float(row[c]) if row[c] not in ("", "null", "NA", "NaN") else math.nan
                                   for c in columns]
    raise ValueError("Unterminated series matrix")


def observed_curves(probes, signals, groups, scale):
    """Keep source-unit averaging within biological groups before taking probe contrasts."""
    observed, used = {}, {}
    for gene, annotated in probes.items():
        used[gene], curves = [], []
        for probe in annotated:
            values = signals.get(probe)
            if values is None or not all(math.isfinite(v) and (scale == "log2" or v > 0) for v in values):
                continue
            means = [mean(values[i] for i in group) for group in groups]
            curve = ([m - means[0] for m in means] if scale == "log2" else
                     [math.log2(m / means[0]) for m in means])
            used[gene].append(probe)
            curves.append(curve)
        observed[gene] = [median(endpoint) for endpoint in zip(*curves)] if curves else [None] * len(groups)
    return observed, used


def score_panel(folds, observed, subset):
    losses = {}
    for g in subset:
        values = observed[g][1:]
        if any(v is None for v in values):
            continue
        losses[g] = {arm: mean(abs(math.log2(p) - y) for p, y in zip(panel[g][1:], values))
                     for arm, panel in folds.items()}
        losses[g]["no_change"] = mean(abs(v) for v in values)
    summary = common.broad.aggregate(losses, subset)
    return summary, losses


def evaluation(raw, series, registration, frozen):
    study = registration["studies"][series]
    matrix = raw / f"{series}_series_matrix.txt.gz"
    sample_order = [s for group in study["samples"] for s in group]
    groups = [[sample_order.index(s) for s in group] for group in study["samples"]]
    selected = {p for probes in study["probes"].values() for p in probes}
    signals = read_signals(matrix, study, selected)
    observed, used = observed_curves(study["probes"], signals, groups, study["scale"])
    subsets = dict(targeted=registration["targeted"], resolved=sorted(registration["identity"]))
    indices = [MINUTES.index(t) for t in study["minutes"]]
    empirical = {g: [v[i] for i in indices] for g, v in common.read_json(COMPARATOR).items()}
    scenarios = {arm: load_forecast(FORECAST[arm], registration) for arm in frozen["arms"]}
    sensitivity, central = [], {}
    protocol_gains, omission_gains = {}, {}

    def collect_gains(collection, losses):
        for gene, row in losses.items():
            for arm, loss in row.items():
                collection.setdefault(gene, {}).setdefault(arm, []).append(row["no_change"] - loss)

    for withdrawal in study["withdrawal"]:
        for dose in study["dose"]:
            models = {arm: {g: [row[study["reference"]][i] for i in indices] for g, row in
                            grids[withdrawal, dose].items()} for arm, grids in scenarios.items()}
            models["zeisel_half_linear"] = empirical
            scores = {name: score_panel(models, observed, genes) for name, genes in subsets.items()}
            collect_gains(protocol_gains, scores["resolved"][1])
            sensitivity.append(dict(withdrawal_h=withdrawal, dose_ng_ml=dose,
                                    summaries={name: score[0] for name, score in scores.items()}))
            if [withdrawal, dose] == study["central"]:
                omitted = {}
                for index, sample in enumerate(sample_order):
                    remaining = [[i for i in group if i != index] for group in groups]
                    variant, _ = observed_curves(used, signals, remaining, study["scale"])
                    omission_scores = {name: score_panel(models, variant, genes) for name, genes in subsets.items()}
                    omitted[sample] = {name: score[0] for name, score in omission_scores.items()}
                    collect_gains(omission_gains, omission_scores["resolved"][1])
                central = dict(summaries={k: v[0] for k, v in scores.items()}, losses=scores["resolved"][1],
                               omitted_sample=omitted)
    bounds = {}
    for name in subsets:
        rows = [s["summaries"][name] for s in sensitivity]
        common.require(all(r["genes"] == rows[0]["genes"] for r in rows), "Unmatched scenario denominator")
        bounds[name] = dict(n=len(rows[0]["genes"]), skill_range={
            arm: [min(r["skill_vs_constant"][arm] for r in rows), max(r["skill_vs_constant"][arm] for r in rows)]
            for arm in rows[0]["mae"]})
    gene_ranges = {label: {gene: {arm: [min(values), max(values)] for arm, values in rows.items()}
                           for gene, rows in gains.items()}
                   for label, gains in [("preparation", protocol_gains), ("omit_sample", omission_gains)]}
    return dict(series=series, minutes=study["minutes"], sample_groups=study["samples"],
                reference=study["reference"], central_preparation=study["central"],
                matrix_sha256=common.sha(matrix), matrix_bytes=matrix.stat().st_size, freeze=frozen,
                used_probes=used, observed_log2=observed, central=central, sensitivity=sensitivity,
                bounds=bounds, per_gene_skill_ranges=gene_ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["register", "freeze", "score"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--with-candidate", action="store_true")
    parser.add_argument("--with-synthesis", action="store_true")
    args = parser.parse_args()
    if args.operation == "register":
        common.save(REGISTRATION, register(args.raw))
        common.save(COMPARATOR, empirical_panel())
        return
    registration = common.read_json(REGISTRATION)
    if args.operation == "freeze":
        common.require(registration == register(args.raw), "Study registration changed")
        common.require(empirical_panel() == common.read_json(COMPARATOR), "Changed half-Zeisel comparator")
        arms = ["parent", "candidate"] if args.with_candidate else ["parent"]
        if args.with_synthesis:
            arms.append("synthesis")
        common.save(FREEZE, seal(registration, arms))
        return
    frozen = common.read_json(FREEZE)
    common.require(frozen == seal(registration, frozen["arms"]), "Study prediction seal changed")
    for series in DESIGN:
        common.save(common.RESULTS / f"flat90_{series.lower()}_protocol_score.json.gz",
                    evaluation(args.raw, series, registration, frozen))


if __name__ == "__main__":
    main()
